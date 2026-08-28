# SPDX-License-Identifier: Apache-2.0
"""
基于 Transformers 的基准引擎。
"""

from __future__ import annotations

import logging
import time
from typing import List, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from routeinfra.core.data import InferenceRequest
from .base import EngineAdapter, EngineRunConfig, EngineRunResult
from .registry import register_engine

logger = logging.getLogger(__name__)


@register_engine("baseline")
class BaselineEngine(EngineAdapter):
    engine_name = "baseline"

    def __init__(self, config: EngineRunConfig):
        super().__init__(config)
        if config.device == "auto" or config.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = config.device
        self._device_map = False  # 多 GPU 时 True

    def _input_device(self):
        """输入应放置的设备。device_map 时用模型首参数所在设备。"""
        if not getattr(self, "_device_map", False) or self.model is None:
            return self.device
        return next(self.model.parameters()).device

    def load_tokenizer(self) -> None:
        tokenizer_path = self.config.tokenizer_path or self.config.model_path
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path,
            trust_remote_code=self.config.trust_remote_code,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def load_model(self) -> None:
        torch_dtype = getattr(torch, self.config.dtype, torch.float16)
        from routeinfra.core.optimization import resolve_attn_implementation

        tp_size = getattr(self.config, "tensor_parallel_size", 1) or 1
        pp_size = getattr(self.config, "pipeline_parallel_size", 1) or 1
        use_multi_gpu = torch.cuda.is_available() and (tp_size > 1 or pp_size > 1)
        device_map = "auto" if use_multi_gpu else None

        attn_impl = resolve_attn_implementation(
            getattr(self.config, "attn_implementation", "sdpa"),
            self.device,
        )
        load_kw = {
            "torch_dtype": torch_dtype,
            "trust_remote_code": self.config.trust_remote_code,
        }
        if device_map:
            load_kw["device_map"] = device_map
            load_kw["low_cpu_mem_usage"] = True
        if attn_impl is not None:
            load_kw["attn_implementation"] = attn_impl
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config.model_path,
                **load_kw,
            )
        except TypeError:
            load_kw.pop("attn_implementation", None)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config.model_path,
                **load_kw,
            )
        if not device_map:
            self.model = self.model.to(self.device)
        else:
            self._device_map = True
        if getattr(self.config, "use_compile", False) and not getattr(
            self.config, "enforce_eager", False
        ):
            try:
                from routeinfra.core.optimization import optimize_model
                from routeinfra.core.optimization.graph import GraphOptimizationConfig

                cfg = GraphOptimizationConfig(
                    use_compile=True,
                    compile_backend=getattr(self.config, "compile_backend", "inductor"),
                    compile_mode=getattr(self.config, "compile_mode", "default"),
                )
                self.model = optimize_model(self.model, cfg)
            except Exception as e:
                logger.warning("图优化跳过: %s", e)

    def generate(self, requests: Sequence[InferenceRequest]) -> EngineRunResult:
        schedule_policy = (self.config.extra or {}).get("schedule_policy", "length_asc")  # Mooncake KV-centric
        if schedule_policy != "fifo":
            from routeinfra.core.scheduling import schedule_requests
            requests = schedule_requests(requests, policy=schedule_policy)

        self.model.eval()
        batch_size = getattr(self.config, "batch_size", 1) or 1
        max_tokens_cap = getattr(self.config, "max_new_tokens", 128) or 128
        input_tokens: List[int] = []
        output_tokens: List[int] = []
        outputs: List[str] = []

        use_amp = getattr(self.config, "use_amp", True)
        amp_ctx = None
        if use_amp and torch.cuda.is_available():
            try:
                from routeinfra.core.optimization.graph import get_amp_context
                amp_ctx = get_amp_context(True, self.config.dtype or "float16")
            except ImportError:
                amp_ctx = None
        if amp_ctx is None:
            from contextlib import nullcontext
            amp_ctx = nullcontext()

        use_pin = (self.config.extra or {}).get("use_pin_memory_input", True)  # vLLM 风格，实测 +15% tok/s
        dev = self._input_device()

        def _move_inputs(inp):
            if use_pin:
                from routeinfra.core.inference import prepare_inputs_for_device
                return prepare_inputs_for_device(inp, dev, pin_memory=True, non_blocking=True)
            if isinstance(inp, dict):
                return {k: v.to(dev, non_blocking=True) if hasattr(v, "to") else v for k, v in inp.items()}
            return inp.to(dev, non_blocking=True) if hasattr(inp, "to") else inp

        start = time.perf_counter()
        if batch_size <= 1:
            for req in requests:
                max_nt = min(req.output_len, max_tokens_cap)
                inputs = self.tokenizer(
                    req.prompt,
                    return_tensors="pt",
                    padding=True,
                )
                inputs = _move_inputs(inputs)
                input_len = inputs["input_ids"].shape[1]
                with amp_ctx:
                    generated = self.model.generate(
                        **inputs,
                        do_sample=False,
                        use_cache=True,
                        max_new_tokens=max_nt,
                        temperature=self.config.temperature,
                        top_p=self.config.top_p,
                    )
                # 仅解码新生成的 token，不含 prompt
                completion_ids = generated[0, input_len:]
                text = self.tokenizer.decode(
                    completion_ids, skip_special_tokens=True
                )
                outputs.append(text)
                input_tokens.append(input_len)
                output_tokens.append(len(completion_ids))
        else:
            use_prefetch = (self.config.extra or {}).get("use_async_prefetch", False)
            if use_prefetch:
                from routeinfra.core.inference import create_prefetch_iterator
                tokenize_fn = lambda p: self.tokenizer(p, return_tensors="pt", padding=True)
                batch_inputs_iter = create_prefetch_iterator(
                    list(requests), batch_size, tokenize_fn, _move_inputs, max_workers=1
                )
            else:
                batch_inputs_iter = None
            for i in range(0, len(requests), batch_size):
                batch = list(requests[i:i + batch_size])
                max_nt = min(max(req.output_len for req in batch), max_tokens_cap)
                try:
                    if use_prefetch:
                        batch, inputs = next(batch_inputs_iter)
                    else:
                        prompts = [req.prompt for req in batch]
                        inputs = self.tokenizer(
                            prompts,
                            return_tensors="pt",
                            padding=True,
                        )
                        inputs = _move_inputs(inputs)
                    with amp_ctx:
                        generated = self.model.generate(
                            **inputs,
                            do_sample=False,
                            use_cache=True,
                            max_new_tokens=max_nt,
                            temperature=self.config.temperature,
                            top_p=self.config.top_p,
                        )
                    pad_id = getattr(
                        self.tokenizer, "pad_token_id", None
                    ) or getattr(self.tokenizer, "eos_token_id", 0)
                    input_lengths = (inputs["input_ids"] != pad_id).sum(dim=1)
                    for j in range(len(batch)):
                        start_idx = int(input_lengths[j].item())
                        completion_ids = generated[j, start_idx:]
                        text = self.tokenizer.decode(
                            completion_ids, skip_special_tokens=True
                        )
                        outputs.append(text)
                        input_tokens.append(start_idx)
                        output_tokens.append(len(completion_ids))
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    import warnings
                    warnings.warn(
                        f"批量推理 OOM，回退到逐条处理 (batch_size={len(batch)})",
                        UserWarning,
                        stacklevel=2,
                    )
                    for req in batch:
                        max_nt = min(req.output_len, max_tokens_cap)
                        inputs = self.tokenizer(
                            req.prompt,
                            return_tensors="pt",
                            padding=True,
                        )
                        inputs = _move_inputs(inputs)
                        input_len = inputs["input_ids"].shape[1]
                        with amp_ctx:
                            generated = self.model.generate(
                                **inputs,
                                do_sample=False,
                                use_cache=True,
                                max_new_tokens=max_nt,
                                temperature=self.config.temperature,
                                top_p=self.config.top_p,
                            )
                        completion_ids = generated[0, input_len:]
                        text = self.tokenizer.decode(
                            completion_ids, skip_special_tokens=True
                        )
                        outputs.append(text)
                        input_tokens.append(input_len)
                        output_tokens.append(len(completion_ids))

        elapsed = time.perf_counter() - start
        return EngineRunResult(
            elapsed_time=elapsed,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            outputs=outputs,
        )
