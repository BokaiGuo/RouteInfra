# SPDX-License-Identifier: Apache-2.0
"""
FusionInfer 推理引擎核心。

整合 match → prefetch → wait → decode 流程，使用统一 KVStoreAdapter。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple, TYPE_CHECKING

from routeinfra.fusion_infer.kv_controller.base import (
    WaitPolicy,
    compute_prefetch_timeout_seconds,
)

if TYPE_CHECKING:
    from routeinfra.fusion_infer.kv_controller.base import KVStoreAdapter


def _get_amp_ctx(use_amp: bool):
    """获取 AMP 上下文。"""
    from contextlib import nullcontext
    if not use_amp or not __import__("torch").cuda.is_available():
        return nullcontext()
    return nullcontext()


def _move_kv_value(value: Any, *, device: Any, dtype: Any) -> Any:
    import torch

    if isinstance(value, torch.Tensor):
        target_dtype = dtype if value.is_floating_point() else value.dtype
        return value.to(device=device, dtype=target_dtype, non_blocking=True)
    if isinstance(value, tuple):
        return tuple(_move_kv_value(item, device=device, dtype=dtype) for item in value)
    if isinstance(value, list):
        return [_move_kv_value(item, device=device, dtype=dtype) for item in value]
    if isinstance(value, dict):
        return {key: _move_kv_value(item, device=device, dtype=dtype) for key, item in value.items()}
    return value


def _normalize_past_key_values(model: Any, past_key_values: Any) -> Any:
    try:
        parameter = next(model.parameters())
    except (AttributeError, StopIteration):
        return past_key_values
    if hasattr(past_key_values, "to_legacy_cache"):
        legacy = past_key_values.to_legacy_cache()
        normalized = _move_kv_value(legacy, device=parameter.device, dtype=parameter.dtype)
        restore = getattr(type(past_key_values), "from_legacy_cache", None)
        return restore(normalized) if callable(restore) else normalized
    return _move_kv_value(
        past_key_values,
        device=parameter.device,
        dtype=parameter.dtype,
    )
    try:
        from routeinfra.core.optimization.graph import get_amp_context
        return get_amp_context(True, "float16")
    except ImportError:
        from contextlib import nullcontext
        return nullcontext()


@dataclass
class FusionEngineConfig:
    """引擎配置。"""
    model_id: str = "qwen"
    device: str = "cuda"
    trust_remote_code: bool = False
    dtype: str = "float16"
    use_compile: bool = False
    use_amp: bool = True
    compile_backend: str = "inductor"
    compile_mode: str = "default"  # default | reduce-overhead | max-autotune
    attn_implementation: str = "flash_attention_2"  # flash_attention_2 | sdpa | eager | auto
    prefetch_min_tokens: int = 32  # 低于此长度不触发 prefetch；生产可设为 256
    use_pin_memory_input: bool = True  # vLLM 风格 pin_memory 加速 CPU→GPU 传输
    tokenize_max_workers: int = 2  # 多线程 tokenize，性能最优默认 2


@dataclass
class GenerateResult:
    """生成结果。"""
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str = "stop"
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BatchGenerateResult:
    """批量生成结果。"""
    outputs: list
    input_tokens: list
    output_tokens: list
    metadata: Dict[str, Any] = field(default_factory=dict)


class FusionEngine:
    """FusionInfer 推理引擎。"""

    def __init__(
        self,
        config: FusionEngineConfig,
        tokenizer: Optional[Any] = None,
        model: Optional[Any] = None,
        kvstore: Optional["KVStoreAdapter"] = None,
    ):
        self.config = config
        self.tokenizer = tokenizer
        self.model = model
        self.kvstore = kvstore

    def _dummy_metadata(self, reason: str, **extra: Any) -> Dict[str, Any]:
        metadata = {
            "dummy_result": True,
            "dummy_reason": reason,
        }
        metadata.update(extra)
        return metadata

    def warmup_cache(self, prefix_texts: List[str]) -> int:
        """
        预填充 KV 缓存（仅当 kvstore 支持 warmup_from_prefill 时有效）。

        Returns:
            成功缓存的 prefix 数量。
        """
        warmup_fn = getattr(self.kvstore, "warmup_from_prefill", None)
        if warmup_fn is None or self.model is None or self.tokenizer is None:
            return 0
        count = 0
        for text in prefix_texts:
            if text.strip() and warmup_fn(
                self.model,
                self.tokenizer,
                self.config.device,
                text.strip(),
                add_special_tokens=False,
            ):
                count += 1
        return count

    def generate(
        self,
        prompt_text: str,
        sampling: Dict[str, Any],
        scope: str = "",
    ) -> GenerateResult:
        """生成补全。"""
        if self.kvstore is not None:
            return self._generate_with_prefetch(prompt_text, sampling, scope)
        return self._generate_baseline(prompt_text, sampling)

    def generate_live(
        self,
        prompt_text: str,
        sampling: Dict[str, Any],
        scope: str = "",
        should_abort: Optional[Callable[[], Optional[str] | bool]] = None,
        on_first_token: Optional[Callable[[], None]] = None,
        on_token: Optional[Callable[[int, int, str, str], None]] = None,
    ) -> GenerateResult:
        """Cooperative generation path used by async serving handles."""
        if self.kvstore is not None:
            return self._generate_with_prefetch_live(
                prompt_text,
                sampling,
                scope,
                should_abort=should_abort,
                on_first_token=on_first_token,
                on_token=on_token,
            )
        return self._generate_baseline_live(
            prompt_text,
            sampling,
            should_abort=should_abort,
            on_first_token=on_first_token,
            on_token=on_token,
        )

    def generate_batch(
        self,
        prompts: list,
        max_tokens_list: list,
        base_sampling: Dict[str, Any],
        scopes: Optional[list] = None,
    ) -> BatchGenerateResult:
        """批量生成（仅 Transformers 路径，暂不支持远程 KV prefetch）。"""
        return self._generate_batch_baseline(prompts, max_tokens_list, base_sampling)

    def generate_batch_from_encoding(
        self,
        enc: Any,
        max_tokens_list: list,
        base_sampling: Dict[str, Any],
        enc_on_device: bool = False,
    ) -> BatchGenerateResult:
        """批量生成（传入已 tokenize 的 enc，供 prefetch 使用）。"""
        if self.model is None or self.tokenizer is None or enc.get("input_ids") is None:
            n = enc["input_ids"].shape[0] if hasattr(enc["input_ids"], "shape") else 1
            return BatchGenerateResult(
                outputs=["OK"] * n,
                input_tokens=[1] * n,
                output_tokens=[1] * n,
                metadata=self._dummy_metadata("generate_batch_from_encoding_missing_runtime"),
            )
        if not enc_on_device and getattr(self.config, "use_pin_memory_input", True):
            from routeinfra.fusion_infer.transfer import prepare_inputs_for_device
            enc = prepare_inputs_for_device(enc, self.config.device, pin_memory=True, non_blocking=True)
        elif not enc_on_device:
            enc = {k: v.to(self.config.device, non_blocking=True) if hasattr(v, "to") else v for k, v in enc.items()}
        return self._run_batch_forward(enc, max_tokens_list, base_sampling)

    def _run_batch_forward(
        self,
        enc: Any,
        max_tokens_list: list,
        base_sampling: Dict[str, Any],
    ) -> BatchGenerateResult:
        """执行批量 generate（enc 已在 device 上）。"""
        import torch
        input_ids = enc["input_ids"]
        attention_mask = enc.get("attention_mask")
        batch_size = input_ids.shape[0]
        max_new_tokens = max(max_tokens_list) if max_tokens_list else 128
        temperature = float(base_sampling.get("temperature", 0.7))
        top_p = float(base_sampling.get("top_p", 0.9))
        do_sample = temperature > 0
        if not do_sample:
            temperature, top_p = 1.0, 1.0
        amp_ctx = _get_amp_ctx(self.config.use_amp)
        with torch.inference_mode(), amp_ctx:
            output = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                use_cache=True,
            )
        if attention_mask is not None:
            input_lengths = attention_mask.sum(dim=1)
        else:
            pad_id = getattr(self.tokenizer, "pad_token_id", None) or 0
            input_lengths = (input_ids != pad_id).sum(dim=1)
        outputs, input_tokens_list, output_tokens_list = [], [], []
        for j in range(batch_size):
            start = int(input_lengths[j].item())
            gen_ids = output[j, start:]
            text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            outputs.append(text)
            input_tokens_list.append(start)
            output_tokens_list.append(len(gen_ids))
        return BatchGenerateResult(
            outputs=outputs,
            input_tokens=input_tokens_list,
            output_tokens=output_tokens_list,
        )

    def _generate_batch_baseline(
        self,
        prompts: list,
        max_tokens_list: list,
        base_sampling: Dict[str, Any],
    ) -> BatchGenerateResult:
        """批量 Transformers 推理。"""
        if self.model is None or self.tokenizer is None or not prompts:
            return BatchGenerateResult(
                outputs=["OK"] * len(prompts),
                input_tokens=[max(1, len(p.split())) for p in prompts],
                output_tokens=[1] * len(prompts),
                metadata=self._dummy_metadata("generate_batch_baseline_missing_runtime"),
            )
        import torch
        max_workers = getattr(self.config, "tokenize_max_workers", 0)
        if max_workers > 1 and len(prompts) > 1:
            from routeinfra.fusion_infer.prefetch import batch_tokenize_parallel
            enc = batch_tokenize_parallel(
                self.tokenizer,
                prompts,
                max_workers=max_workers,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
        else:
            enc = self.tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
        if getattr(self.config, "use_pin_memory_input", True):
            from routeinfra.fusion_infer.transfer import prepare_inputs_for_device
            enc = prepare_inputs_for_device(enc, self.config.device, pin_memory=True, non_blocking=True)
        else:
            enc = {k: v.to(self.config.device, non_blocking=True) if hasattr(v, "to") else v for k, v in enc.items()}
        return self._run_batch_forward(enc, max_tokens_list, base_sampling)

    def _generate_baseline(self, prompt_text: str, sampling: Dict[str, Any]) -> GenerateResult:
        """Transformers baseline 推理。"""
        if self.model is None or self.tokenizer is None:
            prompt_tokens = max(1, len(prompt_text.split()))
            return GenerateResult(
                text="OK",
                prompt_tokens=prompt_tokens,
                completion_tokens=1,
                metadata=self._dummy_metadata("generate_baseline_missing_runtime"),
            )
        import torch
        enc = self.tokenizer(prompt_text, return_tensors="pt", padding=True, truncation=True)
        if getattr(self.config, "use_pin_memory_input", True):
            from routeinfra.fusion_infer.transfer import prepare_inputs_for_device
            moved = prepare_inputs_for_device(enc, self.config.device, pin_memory=True, non_blocking=True)
            input_ids = moved["input_ids"]
            attention_mask = moved.get("attention_mask")
        else:
            input_ids = enc["input_ids"].to(self.config.device, non_blocking=True)
            attention_mask = enc.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.config.device, non_blocking=True)
        max_new_tokens = int(sampling.get("max_tokens", 128))
        temperature = float(sampling.get("temperature", 0.7))
        top_p = float(sampling.get("top_p", 0.9))
        do_sample = temperature > 0
        if not do_sample:
            temperature, top_p = 1.0, 1.0
        amp_ctx = _get_amp_ctx(self.config.use_amp)
        with torch.inference_mode(), amp_ctx:
            output = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                use_cache=True,
            )
        prompt_tokens = input_ids.shape[1]
        generated_ids = output[:, input_ids.shape[1]:]
        text = self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        return GenerateResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=generated_ids.shape[1],
            finish_reason="stop",
        )

    def _generate_baseline_live(
        self,
        prompt_text: str,
        sampling: Dict[str, Any],
        should_abort: Optional[Callable[[], Optional[str] | bool]] = None,
        on_first_token: Optional[Callable[[], None]] = None,
        on_token: Optional[Callable[[int, int, str, str], None]] = None,
    ) -> GenerateResult:
        """Iterative baseline generation with cooperative cancel checks."""
        import torch

        if self.model is None or self.tokenizer is None:
            prompt_tokens = max(1, len(prompt_text.split()))
            return GenerateResult(
                text="OK",
                prompt_tokens=prompt_tokens,
                completion_tokens=1,
                metadata=self._dummy_metadata("generate_baseline_live_missing_runtime"),
            )

        enc = self.tokenizer(prompt_text, return_tensors="pt", padding=True, truncation=True)
        if getattr(self.config, "use_pin_memory_input", True):
            from routeinfra.fusion_infer.transfer import prepare_inputs_for_device
            moved = prepare_inputs_for_device(enc, self.config.device, pin_memory=True, non_blocking=True)
            input_ids = moved["input_ids"]
            attention_mask = moved.get("attention_mask")
        else:
            input_ids = enc["input_ids"].to(self.config.device, non_blocking=True)
            attention_mask = enc.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.config.device, non_blocking=True)

        prompt_tokens = input_ids.shape[1]
        max_new_tokens = int(sampling.get("max_tokens", 128))
        temperature = float(sampling.get("temperature", 0.7))
        do_sample = temperature > 0
        if not do_sample:
            temperature = 1.0
        eos_ids = self._eos_set()
        past_key_values = None
        generated: List[int] = []
        finish_reason = "length"
        amp_ctx = _get_amp_ctx(self.config.use_amp)

        for step in range(max_new_tokens):
            abort_reason = self._abort_reason(should_abort)
            if abort_reason is not None:
                finish_reason = abort_reason
                break
            with torch.inference_mode(), amp_ctx:
                if past_key_values is None:
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=True,
                    )
                else:
                    outputs = self.model(
                        input_ids=input_ids[:, -1:],
                        attention_mask=attention_mask,
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
            past_key_values = outputs.past_key_values
            logits = outputs.logits[:, -1, :]
            abort_reason = self._abort_reason(should_abort)
            if abort_reason is not None:
                finish_reason = abort_reason
                break
            next_token = self._select_next_token(logits, do_sample, temperature)
            next_id = int(next_token.squeeze().item())
            generated.append(next_id)
            if len(generated) == 1 and on_first_token is not None:
                on_first_token()
            self._emit_live_token(
                generated=generated,
                token_id=next_id,
                on_token=on_token,
            )
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            if attention_mask is not None:
                attention_mask = torch.cat(
                    [
                        attention_mask,
                        torch.ones(
                            (attention_mask.shape[0], 1),
                            device=attention_mask.device,
                            dtype=attention_mask.dtype,
                        ),
                    ],
                    dim=-1,
                )
            if eos_ids and next_id in eos_ids:
                finish_reason = "stop"
                break
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        return GenerateResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=len(generated),
            finish_reason=finish_reason,
        )

    def _generate_with_prefetch(
        self,
        prompt_text: str,
        sampling: Dict[str, Any],
        scope: str,
    ) -> GenerateResult:
        """match → prefetch → wait → decode。"""
        token_ids = self._tokenize(prompt_text)
        plan = self.kvstore.match(scope, token_ids)
        matched_len = plan.matched_len
        handle = None
        prefetch_min = getattr(self.config, "prefetch_min_tokens", 32)

        if matched_len >= prefetch_min:
            handle = self.kvstore.prefetch(plan)

        effective_matched_len = 0
        prefetch_timed_out = False
        if handle is not None:
            timeout_s = compute_prefetch_timeout_seconds(matched_len)
            deadline_ts = time.time() + timeout_s
            wait_result = self.kvstore.wait(handle, WaitPolicy.TIMEOUT, deadline_ts=deadline_ts)
            if wait_result.ready:
                effective_matched_len = int(wait_result.effective_len or matched_len)
            prefetch_timed_out = bool(wait_result.timed_out)
            try:
                from routeinfra.core.observability import record_kv_metrics
                record_kv_metrics(
                    matched_len=matched_len,
                    prefetch_timeout=prefetch_timed_out,
                    effective_matched_len=effective_matched_len,
                )
            except ImportError:
                pass

        prefetch_attempted = bool(handle is not None and getattr(handle, "_prefetch_attempted", True))
        kv_metadata = {
            "kv_matched_tokens": matched_len,
            "kv_effective_cache_hit_tokens": effective_matched_len,
            "kv_prefetch_attempted": prefetch_attempted,
            "kv_prefetch_timeout": prefetch_timed_out,
        }

        # 方案 B：若 KVStore 提供 past_key_values，则 decode-only 跳过 prefix 计算
        if effective_matched_len > 0 and self.model is not None and self.tokenizer is not None:
            past_kv = getattr(self.kvstore, "get_past_key_values", None)
            if past_kv is not None:
                pkv = past_kv(plan)
                if pkv is not None:
                    result = self._generate_with_kv_injection(
                        prompt_text, sampling, plan, effective_matched_len, pkv
                    )
                    result.metadata.update(kv_metadata)
                    return result

        if self.model is not None and self.tokenizer is not None:
            result = self._generate_baseline(prompt_text, sampling)
            result.metadata.update(kv_metadata)
            return result
        return GenerateResult(
            text="OK",
            prompt_tokens=len(token_ids),
            completion_tokens=1,
            metadata=self._dummy_metadata(
                "generate_with_prefetch_missing_runtime",
                **kv_metadata,
            ),
        )

    def _generate_with_prefetch_live(
        self,
        prompt_text: str,
        sampling: Dict[str, Any],
        scope: str,
        should_abort: Optional[Callable[[], Optional[str] | bool]] = None,
        on_first_token: Optional[Callable[[], None]] = None,
        on_token: Optional[Callable[[int, int, str, str], None]] = None,
    ) -> GenerateResult:
        """Prefetch path with cooperative checks for async live cancel."""
        token_ids = self._tokenize(prompt_text)
        abort_reason = self._abort_reason(should_abort)
        if abort_reason is not None:
            return GenerateResult(
                text="",
                prompt_tokens=len(token_ids),
                completion_tokens=0,
                finish_reason=abort_reason,
            )

        plan = self.kvstore.match(scope, token_ids)
        matched_len = plan.matched_len
        handle = None
        prefetch_min = getattr(self.config, "prefetch_min_tokens", 32)
        if matched_len >= prefetch_min:
            handle = self.kvstore.prefetch(plan)

        effective_matched_len = 0
        prefetch_timed_out = False
        if handle is not None:
            timeout_s = compute_prefetch_timeout_seconds(matched_len)
            hard_deadline_ts = time.time() + timeout_s
            while time.time() < hard_deadline_ts:
                abort_reason = self._abort_reason(should_abort)
                if abort_reason is not None:
                    return GenerateResult(
                        text="",
                        prompt_tokens=len(token_ids),
                        completion_tokens=0,
                        finish_reason=abort_reason,
                    )
                wait_deadline = min(hard_deadline_ts, time.time() + 0.05)
                wait_result = self.kvstore.wait(
                    handle,
                    WaitPolicy.TIMEOUT,
                    deadline_ts=wait_deadline,
                )
                if wait_result.ready:
                    effective_matched_len = int(wait_result.effective_len or matched_len)
                    prefetch_timed_out = bool(wait_result.timed_out)
                    break
                prefetch_timed_out = bool(wait_result.timed_out)
            try:
                from routeinfra.core.observability import record_kv_metrics
                record_kv_metrics(
                    matched_len=matched_len,
                    prefetch_timeout=prefetch_timed_out,
                    effective_matched_len=effective_matched_len,
                )
            except ImportError:
                pass

        prefetch_attempted = bool(handle is not None and getattr(handle, "_prefetch_attempted", True))
        kv_metadata = {
            "kv_matched_tokens": matched_len,
            "kv_effective_cache_hit_tokens": effective_matched_len,
            "kv_prefetch_attempted": prefetch_attempted,
            "kv_prefetch_timeout": prefetch_timed_out,
        }

        if effective_matched_len > 0 and self.model is not None and self.tokenizer is not None:
            past_kv = getattr(self.kvstore, "get_past_key_values", None)
            if past_kv is not None:
                pkv = past_kv(plan)
                if pkv is not None:
                    result = self._generate_with_kv_injection_live(
                        prompt_text,
                        sampling,
                        plan,
                        effective_matched_len,
                        pkv,
                        should_abort=should_abort,
                        on_first_token=on_first_token,
                        on_token=on_token,
                    )
                    result.metadata.update(kv_metadata)
                    return result

        if self.model is not None and self.tokenizer is not None:
            result = self._generate_baseline_live(
                prompt_text,
                sampling,
                should_abort=should_abort,
                on_first_token=on_first_token,
                on_token=on_token,
            )
            result.metadata.update(kv_metadata)
            return result
        return GenerateResult(
            text="OK",
            prompt_tokens=len(token_ids),
            completion_tokens=1,
            finish_reason="stop",
            metadata=self._dummy_metadata(
                "generate_with_prefetch_live_missing_runtime",
                **kv_metadata,
            ),
        )

    def _generate_with_kv_injection(
        self,
        prompt_text: str,
        sampling: Dict[str, Any],
        plan: Any,
        matched_len: int,
        past_key_values: Any,
    ) -> GenerateResult:
        """Decode-only：使用 prefetch 的 KV 跳过 prefix 计算。
        需 KVStore.get_past_key_values(plan) 返回 HF 格式 past_key_values。
        此处实现手动 decode 循环（HF generate 不支持注入 past）。
        """
        import torch
        token_ids = self._tokenize(prompt_text)
        if matched_len <= 0 or matched_len >= len(token_ids):
            return self._generate_baseline(prompt_text, sampling)
        rest = token_ids[matched_len:]
        max_new_tokens = int(sampling.get("max_tokens", 128))
        temperature = float(sampling.get("temperature", 0.7))
        do_sample = temperature > 0
        if not do_sample:
            temperature = 1.0
        amp_ctx = _get_amp_ctx(self.config.use_amp)
        eos_id = getattr(self.tokenizer, "eos_token_id", None) or getattr(
            self.tokenizer, "pad_token_id", None
        )
        eos_set = {eos_id} if eos_id is not None else set()

        pkv = _normalize_past_key_values(self.model, past_key_values)
        with torch.inference_mode(), amp_ctx:
            if rest:
                inp = torch.tensor(
                    [rest], dtype=torch.long, device=self.config.device
                )
            else:
                inp = torch.tensor(
                    [[token_ids[-1]]], dtype=torch.long, device=self.config.device
                )
            out = self.model(
                input_ids=inp,
                past_key_values=pkv,
                use_cache=True,
            )
            pkv = out.past_key_values
            logits = out.logits[:, -1, :]
            if do_sample:
                next_id = torch.multinomial(
                    torch.softmax(logits / temperature, dim=-1), 1
                ).item()
            else:
                next_id = logits.argmax(dim=-1).item()
            generated = [next_id]
            if eos_set and next_id in eos_set:
                pass
            else:
                for _ in range(max_new_tokens - 1):
                    inp = torch.tensor(
                        [[next_id]], dtype=torch.long, device=self.config.device
                    )
                    out = self.model(
                        input_ids=inp,
                        past_key_values=pkv,
                        use_cache=True,
                    )
                    pkv = out.past_key_values
                    logits = out.logits[:, -1, :]
                    if do_sample:
                        next_id = torch.multinomial(
                            torch.softmax(logits / temperature, dim=-1), 1
                        ).item()
                    else:
                        next_id = logits.argmax(dim=-1).item()
                    generated.append(next_id)
                    if eos_set and next_id in eos_set:
                        break
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        return GenerateResult(
            text=text,
            prompt_tokens=len(token_ids),
            completion_tokens=len(generated),
            finish_reason="stop",
        )

    def _generate_with_kv_injection_live(
        self,
        prompt_text: str,
        sampling: Dict[str, Any],
        plan: Any,
        matched_len: int,
        past_key_values: Any,
        should_abort: Optional[Callable[[], Optional[str] | bool]] = None,
        on_first_token: Optional[Callable[[], None]] = None,
        on_token: Optional[Callable[[int, int, str, str], None]] = None,
    ) -> GenerateResult:
        """Decode-only path with cooperative cancel checks."""
        import torch

        del plan
        token_ids = self._tokenize(prompt_text)
        if matched_len <= 0 or matched_len >= len(token_ids):
            return self._generate_baseline_live(
                prompt_text,
                sampling,
                should_abort=should_abort,
                on_first_token=on_first_token,
            )
        rest = token_ids[matched_len:]
        max_new_tokens = int(sampling.get("max_tokens", 128))
        temperature = float(sampling.get("temperature", 0.7))
        do_sample = temperature > 0
        if not do_sample:
            temperature = 1.0
        eos_set = self._eos_set()
        pkv = _normalize_past_key_values(self.model, past_key_values)
        generated: List[int] = []
        finish_reason = "length"
        amp_ctx = _get_amp_ctx(self.config.use_amp)

        with torch.inference_mode(), amp_ctx:
            abort_reason = self._abort_reason(should_abort)
            if abort_reason is not None:
                return GenerateResult(
                    text="",
                    prompt_tokens=len(token_ids),
                    completion_tokens=0,
                    finish_reason=abort_reason,
                )
            if rest:
                inp = torch.tensor(
                    [rest], dtype=torch.long, device=self.config.device
                )
            else:
                inp = torch.tensor(
                    [[token_ids[-1]]], dtype=torch.long, device=self.config.device
                )
            out = self.model(
                input_ids=inp,
                past_key_values=pkv,
                use_cache=True,
            )
            pkv = out.past_key_values
            logits = out.logits[:, -1, :]
            abort_reason = self._abort_reason(should_abort)
            if abort_reason is not None:
                return GenerateResult(
                    text="",
                    prompt_tokens=len(token_ids),
                    completion_tokens=0,
                    finish_reason=abort_reason,
                )
            next_id = int(self._select_next_token(logits, do_sample, temperature).squeeze().item())
            generated.append(next_id)
            if on_first_token is not None:
                on_first_token()
            self._emit_live_token(
                generated=generated,
                token_id=next_id,
                on_token=on_token,
            )
            if eos_set and next_id in eos_set:
                finish_reason = "stop"
            else:
                finish_reason = "length"
                for _ in range(max_new_tokens - 1):
                    abort_reason = self._abort_reason(should_abort)
                    if abort_reason is not None:
                        finish_reason = abort_reason
                        break
                    inp = torch.tensor(
                        [[next_id]], dtype=torch.long, device=self.config.device
                    )
                    out = self.model(
                        input_ids=inp,
                        past_key_values=pkv,
                        use_cache=True,
                    )
                    pkv = out.past_key_values
                    logits = out.logits[:, -1, :]
                    abort_reason = self._abort_reason(should_abort)
                    if abort_reason is not None:
                        finish_reason = abort_reason
                        break
                    next_id = int(self._select_next_token(logits, do_sample, temperature).squeeze().item())
                    generated.append(next_id)
                    self._emit_live_token(
                        generated=generated,
                        token_id=next_id,
                        on_token=on_token,
                    )
                    if eos_set and next_id in eos_set:
                        finish_reason = "stop"
                        break
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        return GenerateResult(
            text=text,
            prompt_tokens=len(token_ids),
            completion_tokens=len(generated),
            finish_reason=finish_reason,
        )

    def _tokenize(self, prompt_text: str) -> list:
        """将 prompt 转为 token_ids。"""
        if self.tokenizer is None:
            return [0] * max(1, len(prompt_text) // 4)
        enc = self.tokenizer(prompt_text, return_tensors=None, add_special_tokens=False)
        ids = enc.get("input_ids", []) if isinstance(enc, dict) else getattr(enc, "input_ids", [])
        if isinstance(ids, list) and ids and isinstance(ids[0], list):
            return list(ids[0])
        if hasattr(ids, "tolist"):
            return ids.tolist()
        return list(ids) if ids else [0]

    def generate_stream(
        self,
        prompt_text: str,
        sampling: Dict[str, Any],
        scope: str = "",
    ) -> Generator[Tuple[str, int, Optional[str]], None, None]:
        """流式生成。"""
        if self.model is None or self.tokenizer is None:
            yield "OK", max(1, len(prompt_text.split())), "stop"
            return
        for delta, pt, fr in self._stream_baseline(prompt_text, sampling):
            yield delta, pt, fr

    def _stream_baseline(
        self, prompt_text: str, sampling: Dict[str, Any]
    ) -> Generator[Tuple[str, int, Optional[str]], None, None]:
        """Token-by-token 流式生成。"""
        import torch
        enc = self.tokenizer(prompt_text, return_tensors="pt", padding=True, truncation=True)
        input_ids = enc["input_ids"].to(self.config.device, non_blocking=True)
        attention_mask = enc.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.config.device, non_blocking=True)
        max_new_tokens = int(sampling.get("max_tokens", 128))
        temperature = float(sampling.get("temperature", 0.7))
        do_sample = temperature > 0
        if not do_sample:
            temperature = 1.0
        prompt_tokens = input_ids.shape[1]
        eos_ids = getattr(self.tokenizer, "eos_token_id", None) or getattr(self.tokenizer, "pad_token_id", None)
        eos_ids = set(eos_ids) if isinstance(eos_ids, (list, tuple)) else ({eos_ids} if eos_ids else set())
        past_key_values = None
        amp_ctx = _get_amp_ctx(self.config.use_amp)
        for _ in range(max_new_tokens):
            with torch.inference_mode(), amp_ctx:
                if past_key_values is None:
                    outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
                else:
                    outputs = self.model(input_ids=input_ids[:, -1:], attention_mask=attention_mask,
                                        past_key_values=past_key_values, use_cache=True)
            past_key_values = outputs.past_key_values
            logits = outputs.logits[:, -1, :]
            next_token = torch.multinomial(torch.softmax(logits / temperature, dim=-1), 1) if do_sample else logits.argmax(dim=-1, keepdim=True)
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            if attention_mask is not None:
                attention_mask = torch.cat([attention_mask, torch.ones((1, 1), device=attention_mask.device, dtype=attention_mask.dtype)], dim=-1)
            delta = self.tokenizer.decode(next_token[0], skip_special_tokens=True)
            nt_id = int(next_token.squeeze().item())
            finish = "stop" if (eos_ids and nt_id in eos_ids) else ("length" if _ >= max_new_tokens - 1 else None)
            yield delta, prompt_tokens, finish
            if finish:
                return

    def _abort_reason(
        self,
        should_abort: Optional[Callable[[], Optional[str] | bool]],
    ) -> Optional[str]:
        if should_abort is None:
            return None
        result = should_abort()
        if not result:
            return None
        if isinstance(result, str):
            return result
        return "cancelled"

    def _eos_set(self) -> set[int]:
        eos_id = getattr(self.tokenizer, "eos_token_id", None) or getattr(
            self.tokenizer, "pad_token_id", None
        )
        if eos_id is None:
            return set()
        if isinstance(eos_id, (list, tuple, set)):
            return {int(item) for item in eos_id}
        return {int(eos_id)}

    def _select_next_token(
        self,
        logits: Any,
        do_sample: bool,
        temperature: float,
    ) -> Any:
        import torch

        if do_sample:
            return torch.multinomial(
                torch.softmax(logits / temperature, dim=-1),
                1,
            )
        return logits.argmax(dim=-1, keepdim=True)

    def _emit_live_token(
        self,
        generated: List[int],
        token_id: int,
        on_token: Optional[Callable[[int, int, str, str], None]],
    ) -> None:
        if on_token is None or self.tokenizer is None:
            return
        delta_text = self._decode_token_text(token_id)
        output_text = self.tokenizer.decode(generated, skip_special_tokens=True)
        on_token(token_id, len(generated), delta_text, output_text)

    def _decode_token_text(self, token_id: int) -> str:
        if self.tokenizer is None:
            return str(token_id)
        return self.tokenizer.decode([token_id], skip_special_tokens=True)
