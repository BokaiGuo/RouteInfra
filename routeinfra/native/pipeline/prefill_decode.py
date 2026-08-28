# SPDX-License-Identifier: Apache-2.0
"""
Prefill/Decode Pipeline - 接入 ContinuousBatchScheduler。

将请求按 prefill / decode 分离调度，支持 continuous batching。
使用 KVCacheBlockManager 管理 Paged KV，打通 prefill scatter / decode gather。
"""

from __future__ import annotations

import time
import torch
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from routeinfra.core.runtime_metrics import RequestRunMetrics
from routeinfra.native.paged_kv import BlockAllocator, KVCacheBlockManager
from routeinfra.native.scheduler import (
    ContinuousBatchScheduler,
    RequestState,
    ScheduledRequest,
    SchedulerOutput,
)


def _model_config_to_kv_params(config: Any) -> Dict[str, int]:
    """从 HF model.config 提取 KV cache 参数。"""
    num_layers = getattr(config, "num_hidden_layers", None) or getattr(
        config, "n_layer", 32
    )
    num_attn = getattr(config, "num_attention_heads", 8)
    num_kv = getattr(config, "num_key_value_heads", None) or num_attn
    hidden = getattr(config, "hidden_size", 1024)
    head_size = hidden // num_attn
    return {
        "num_layers": num_layers,
        "num_kv_heads": num_kv,
        "head_size": head_size,
    }


@dataclass
class PrefillDecodeResult:
    """Pipeline 输出。"""
    request_id: str
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str = "stop"


@dataclass
class _RequestLifecycle:
    """Internal timing state for a single scheduled request."""

    enqueue_ts: float
    prefill_start_ts: Optional[float] = None
    first_token_ts: Optional[float] = None
    finish_ts: Optional[float] = None
    finish_reason: str = "stop"


class PrefillDecodeEngine:
    """
    Prefill/Decode 流水线引擎。

    使用 ContinuousBatchScheduler 调度，每轮：
    1. schedule() 获取 prefill_batch + decode_batch
    2. 执行 prefill（对新请求编码，scatter 到 block）
    3. 执行 decode step（gather 从 block，生成 1 token，scatter 新 token）
    4. 更新 scheduler 状态
    5. 重复直至无更多工作
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        device: str = "cuda",
        max_prefill_tokens: int = 8192,
        max_decode_batch: int = 256,
        num_blocks: int = 512,
        block_size: int = 16,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.scheduler = ContinuousBatchScheduler(
            max_prefill_tokens=max_prefill_tokens,
            max_decode_batch_size=max_decode_batch,
        )
        self._results: Dict[str, PrefillDecodeResult] = {}
        self._request_blocks: Dict[str, List[int]] = {}
        self._request_output_ids: Dict[str, List[int]] = {}
        self._request_prompt_len: Dict[str, int] = {}
        self._request_lifecycle: Dict[str, _RequestLifecycle] = {}
        self._request_order: List[str] = []
        self._eos_id = getattr(tokenizer, "eos_token_id", None) or getattr(
            tokenizer, "pad_token_id", None
        )

        params = _model_config_to_kv_params(getattr(model, "config", None) or {})
        allocator = BlockAllocator(
            num_blocks=num_blocks,
            block_size=block_size,
            num_layers=params["num_layers"],
            num_kv_heads=params["num_kv_heads"],
            head_size=params["head_size"],
        )
        self.kv_manager = KVCacheBlockManager(allocator=allocator)
        self.kv_manager.init_cache(device)

    def add_request(
        self,
        request_id: str,
        prompt: str,
        max_new_tokens: int = 128,
        enqueue_ts: Optional[float] = None,
    ) -> None:
        """添加请求到调度队列。"""
        enc = self.tokenizer(prompt, return_tensors="pt")
        token_ids = enc["input_ids"][0].tolist()
        self.scheduler.add_request(request_id, token_ids, max_new_tokens)
        self._request_output_ids[request_id] = []
        self._request_prompt_len[request_id] = len(token_ids)
        self._request_lifecycle[request_id] = _RequestLifecycle(
            enqueue_ts=enqueue_ts if enqueue_ts is not None else time.perf_counter()
        )
        self._request_order.append(request_id)

    def run_step(self) -> SchedulerOutput:
        """
        执行一轮调度。

        Returns:
            SchedulerOutput: 含 prefill_requests, decode_requests, finished_ids
        """
        return self.scheduler.schedule()

    def _prefill_requests(
        self,
        requests: List[ScheduledRequest],
    ) -> None:
        """对 prefill batch 执行 model forward，scatter 到 block。"""
        if not requests:
            return
        for req in requests:
            lifecycle = self._request_lifecycle.get(req.request_id)
            if lifecycle is not None and lifecycle.prefill_start_ts is None:
                lifecycle.prefill_start_ts = time.perf_counter()
            tokens = req.token_ids
            block_ids = self.kv_manager.allocator.allocate(
                (len(tokens) + self.kv_manager.allocator.block_size - 1)
                // self.kv_manager.allocator.block_size
            )
            if block_ids is None:
                self.scheduler.update_after_prefill(req.request_id, 0)
                continue
            self._request_blocks[req.request_id] = block_ids
            inp = torch.tensor(
                [tokens],
                dtype=torch.long,
                device=self.device,
            )
            with torch.inference_mode():
                out = self.model(input_ids=inp, use_cache=True)
            self.kv_manager.scatter_past_key_values(
                out.past_key_values,
                block_ids,
                start_idx=0,
            )
            self.scheduler.update_after_prefill(req.request_id, len(tokens))

    def _decode_requests(
        self,
        requests: List[ScheduledRequest],
    ) -> None:
        """对 decode batch 执行 1 step decode，scatter 新 token 到 block。"""
        if not requests:
            return
        eos_set = {self._eos_id} if self._eos_id is not None else set()
        for req in requests:
            block_ids = self._request_blocks.get(req.request_id)
            if block_ids is None:
                continue
            num_computed = req.num_computed
            past = self.kv_manager.blocks_to_past_key_values(
                block_ids,
                batch_size=1,
                num_tokens=num_computed,
            )
            if num_computed < len(req.token_ids):
                next_token_id = req.token_ids[num_computed]
                inp = torch.tensor(
                    [[next_token_id]],
                    dtype=torch.long,
                    device=self.device,
                )
            else:
                prev_ids = self._request_output_ids.get(req.request_id, [])
                last_id = prev_ids[-1] if prev_ids else req.token_ids[-1]
                inp = torch.tensor(
                    [[last_id]],
                    dtype=torch.long,
                    device=self.device,
                )
            with torch.inference_mode():
                out = self.model(
                    input_ids=inp,
                    past_key_values=past,
                    use_cache=True,
                )
            logits = out.logits[:, -1, :]
            next_id = logits.argmax(dim=-1).item()
            self._request_output_ids.setdefault(req.request_id, []).append(next_id)
            lifecycle = self._request_lifecycle.get(req.request_id)
            if lifecycle is not None and lifecycle.first_token_ts is None:
                lifecycle.first_token_ts = time.perf_counter()
            new_len = num_computed + 1
            if new_len > len(block_ids) * self.kv_manager.allocator.block_size:
                extra = self.kv_manager.allocator.allocate(1)
                if extra:
                    block_ids = block_ids + extra
                    self._request_blocks[req.request_id] = block_ids
            self.kv_manager.scatter_past_key_values(
                out.past_key_values,
                block_ids,
                start_idx=num_computed,
            )
            self.scheduler.update_after_decode(req.request_id, 1)
            if next_id in eos_set:
                req.num_computed = len(req.token_ids) + req.max_new_tokens
                text = self.tokenizer.decode(
                    self._request_output_ids[req.request_id],
                    skip_special_tokens=True,
                )
                finish_ts = time.perf_counter()
                if lifecycle is not None:
                    lifecycle.finish_ts = finish_ts
                    lifecycle.finish_reason = "stop"
                self._results[req.request_id] = PrefillDecodeResult(
                    request_id=req.request_id,
                    text=text,
                    prompt_tokens=len(req.token_ids),
                    completion_tokens=len(self._request_output_ids[req.request_id]),
                    finish_reason="stop",
                )

    def run_to_completion(
        self,
        max_rounds: int = 1000,
    ) -> List[PrefillDecodeResult]:
        """
        运行至所有请求完成，接入实际 prefill/decode forward。
        """
        results: List[PrefillDecodeResult] = []
        for _ in range(max_rounds):
            out = self.run_step()
            if out.finished_ids:
                for rid in out.finished_ids:
                    lifecycle = self._request_lifecycle.get(rid)
                    if lifecycle is not None and lifecycle.finish_ts is None:
                        lifecycle.finish_ts = time.perf_counter()
                        lifecycle.finish_reason = "length"
                    if rid in self._results:
                        results.append(self._results[rid])
                    else:
                        prompt_len = self._request_prompt_len.get(rid, 0)
                        out_ids = self._request_output_ids.get(rid, [])
                        text = self.tokenizer.decode(out_ids, skip_special_tokens=True)
                        self._results[rid] = PrefillDecodeResult(
                            request_id=rid,
                            text=text,
                            prompt_tokens=prompt_len,
                            completion_tokens=len(out_ids),
                            finish_reason="length",
                        )
                        results.append(self._results[rid])
            self._prefill_requests(out.prefill_requests)
            self._decode_requests(out.decode_requests)
            if not out.prefill_requests and not out.decode_requests and not out.finished_ids:
                break
        return results

    def request_metrics(self) -> List[RequestRunMetrics]:
        """Return per-request latency metrics for serving analysis."""
        metrics: List[RequestRunMetrics] = []
        for request_id in self._request_order:
            lifecycle = self._request_lifecycle.get(request_id)
            if lifecycle is None:
                continue
            result = self._results.get(request_id)
            prompt_tokens = self._request_prompt_len.get(request_id, 0)
            completion_tokens = len(self._request_output_ids.get(request_id, []))
            prefill_start = lifecycle.prefill_start_ts or lifecycle.enqueue_ts
            finish_ts = lifecycle.finish_ts or time.perf_counter()
            ttft_ms = None
            if lifecycle.first_token_ts is not None:
                ttft_ms = max(0.0, (lifecycle.first_token_ts - lifecycle.enqueue_ts) * 1000.0)
            tpot_ms = None
            if (
                lifecycle.first_token_ts is not None
                and completion_tokens > 1
                and finish_ts >= lifecycle.first_token_ts
            ):
                tpot_ms = (
                    (finish_ts - lifecycle.first_token_ts) * 1000.0
                    / max(1, completion_tokens - 1)
                )
            metrics.append(
                RequestRunMetrics(
                    request_id=request_id,
                    admission_delay_ms=max(0.0, (prefill_start - lifecycle.enqueue_ts) * 1000.0),
                    queue_latency_ms=max(0.0, (prefill_start - lifecycle.enqueue_ts) * 1000.0),
                    ttft_ms=ttft_ms,
                    tpot_ms=tpot_ms,
                    run_latency_ms=max(0.0, (finish_ts - prefill_start) * 1000.0),
                    latency_ms=max(0.0, (finish_ts - lifecycle.enqueue_ts) * 1000.0),
                    prompt_tokens=result.prompt_tokens if result is not None else prompt_tokens,
                    completion_tokens=result.completion_tokens if result is not None else completion_tokens,
                    finish_reason=lifecycle.finish_reason,
                    scheduler_state=RequestState.FINISHED.value
                    if request_id in self._results
                    else RequestState.DECODE.value,
                    scheduler_state_reason=lifecycle.finish_reason,
                )
            )
        return metrics
