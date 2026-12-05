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
    DynamicBatchingController,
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

    支持动态批处理：根据 GPU 利用率实时调整 batch size。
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
        enable_dynamic_batching: bool = False,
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

        # Dynamic batching controller
        self.enable_dynamic_batching = enable_dynamic_batching
        self.dynamic_batching: Optional[DynamicBatchingController] = None
        if enable_dynamic_batching:
            self.dynamic_batching = DynamicBatchingController(
                initial_prefill_tokens=max_prefill_tokens,
                initial_decode_batch=max_decode_batch,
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
        # 动态调整 batch size
        if self.enable_dynamic_batching and self.dynamic_batching is not None:
            config = self.dynamic_batching.get_current_config()
            self.scheduler.update_limits(
                max_prefill_tokens=config.prefill_tokens,
                max_decode_batch_size=config.decode_batch_size,
            )

        return self.scheduler.schedule()

    def _prefill_requests(
        self,
        requests: List[ScheduledRequest],
    ) -> None:
        """对 prefill batch 执行 model forward，scatter 到 block。"""
        if not requests:
            return

        # 批量处理：收集所有可以批处理的请求
        valid_requests = []
        request_token_lengths = []

        for req in requests:
            lifecycle = self._request_lifecycle.get(req.request_id)
            if lifecycle is not None and lifecycle.prefill_start_ts is None:
                lifecycle.prefill_start_ts = time.perf_counter()

            tokens = req.token_ids
            num_blocks_needed = (len(tokens) + self.kv_manager.allocator.block_size - 1) // self.kv_manager.allocator.block_size
            block_ids = self.kv_manager.allocator.allocate(num_blocks_needed)

            if block_ids is None:
                self.scheduler.update_after_prefill(req.request_id, 0)
                continue

            self._request_blocks[req.request_id] = block_ids
            valid_requests.append(req)
            request_token_lengths.append(len(tokens))

        if not valid_requests:
            return

        # 批量前向传播：拼接所有输入
        if len(valid_requests) == 1:
            # 单个请求，保持原有逻辑
            req = valid_requests[0]
            inp = torch.tensor([req.token_ids], dtype=torch.long, device=self.device)
            with torch.inference_mode():
                out = self.model(input_ids=inp, use_cache=True)
            self.kv_manager.scatter_past_key_values(
                out.past_key_values,
                self._request_blocks[req.request_id],
                start_idx=0,
            )
            self.scheduler.update_after_prefill(req.request_id, len(req.token_ids))
        else:
            # 多个请求，批量处理
            max_len = max(request_token_lengths)
            batch_input_ids = []
            attention_mask = []

            for req in valid_requests:
                tokens = req.token_ids
                pad_len = max_len - len(tokens)
                # 左侧填充（对于 causal LM，左侧填充是标准做法）
                padded_tokens = [0] * pad_len + tokens
                batch_input_ids.append(padded_tokens)
                # attention_mask: 1 for real tokens, 0 for padding
                mask = [0] * pad_len + [1] * len(tokens)
                attention_mask.append(mask)

            inp = torch.tensor(batch_input_ids, dtype=torch.long, device=self.device)
            attn_mask = torch.tensor(attention_mask, dtype=torch.long, device=self.device)

            with torch.inference_mode():
                out = self.model(input_ids=inp, attention_mask=attn_mask, use_cache=True)

            # 将批量输出分散到各个请求的 blocks
            for i, req in enumerate(valid_requests):
                # 提取第 i 个请求的 KV cache
                req_past_kv = []
                for layer_kv in out.past_key_values:
                    k, v = layer_kv
                    # 只取该请求的有效部分（去掉 padding）
                    req_len = request_token_lengths[i]
                    pad_len = max_len - req_len
                    req_k = k[i:i+1, :, pad_len:, :]  # [1, num_heads, req_len, head_size]
                    req_v = v[i:i+1, :, pad_len:, :]
                    req_past_kv.append((req_k, req_v))

                self.kv_manager.scatter_past_key_values(
                    tuple(req_past_kv),
                    self._request_blocks[req.request_id],
                    start_idx=0,
                )
                self.scheduler.update_after_prefill(req.request_id, request_token_lengths[i])

    def _decode_requests(
        self,
        requests: List[ScheduledRequest],
    ) -> None:
        """对 decode batch 执行 1 step decode，scatter 新 token 到 block。"""
        if not requests:
            return

        eos_set = {self._eos_id} if self._eos_id is not None else set()

        # 批量处理：收集所有可以批处理的请求
        valid_requests = []
        batch_past_kvs = []
        batch_input_ids = []
        request_num_tokens = []

        for req in requests:
            block_ids = self._request_blocks.get(req.request_id)
            if block_ids is None:
                continue

            num_computed = req.num_computed
            request_num_tokens.append(num_computed)

            # 准备输入 token
            if num_computed < len(req.token_ids):
                next_token_id = req.token_ids[num_computed]
            else:
                prev_ids = self._request_output_ids.get(req.request_id, [])
                next_token_id = prev_ids[-1] if prev_ids else req.token_ids[-1]

            batch_input_ids.append(next_token_id)
            valid_requests.append(req)

            # 准备 past_key_values
            past = self.kv_manager.blocks_to_past_key_values(
                block_ids,
                batch_size=1,
                num_tokens=num_computed,
            )
            batch_past_kvs.append(past)

        if not valid_requests:
            return

        # 批量处理
        if len(valid_requests) == 1:
            # 单个请求，保持原有逻辑
            req = valid_requests[0]
            inp = torch.tensor([[batch_input_ids[0]]], dtype=torch.long, device=self.device)
            past = batch_past_kvs[0]

            with torch.inference_mode():
                out = self.model(input_ids=inp, past_key_values=past, use_cache=True)

            logits = out.logits[:, -1, :]
            next_id = logits.argmax(dim=-1).item()
            self._request_output_ids.setdefault(req.request_id, []).append(next_id)

            lifecycle = self._request_lifecycle.get(req.request_id)
            if lifecycle is not None and lifecycle.first_token_ts is None:
                lifecycle.first_token_ts = time.perf_counter()

            num_computed = req.num_computed
            new_len = num_computed + 1
            block_ids = self._request_blocks[req.request_id]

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
                self._finalize_request(req, next_id, eos_set)
        else:
            # 多个请求，批量处理
            batch_size = len(valid_requests)
            inp = torch.tensor([[tid] for tid in batch_input_ids], dtype=torch.long, device=self.device)

            # 合并 past_key_values - 需要处理变长序列
            max_seq_len = max(request_num_tokens)
            merged_past_kvs = []

            # 遍历每一层
            num_layers = len(batch_past_kvs[0])
            for layer_idx in range(num_layers):
                layer_keys = []
                layer_values = []

                for req_idx, past_kv in enumerate(batch_past_kvs):
                    k, v = past_kv[layer_idx]
                    seq_len = request_num_tokens[req_idx]
                    pad_len = max_seq_len - seq_len

                    if pad_len > 0:
                        # 左侧填充（padding 在左侧对 causal attention 不影响）
                        k_pad = torch.zeros(
                            (k.shape[0], k.shape[1], pad_len, k.shape[3]),
                            dtype=k.dtype,
                            device=k.device
                        )
                        v_pad = torch.zeros(
                            (v.shape[0], v.shape[1], pad_len, v.shape[3]),
                            dtype=v.dtype,
                            device=v.device
                        )
                        k = torch.cat([k_pad, k], dim=2)
                        v = torch.cat([v_pad, v], dim=2)

                    layer_keys.append(k)
                    layer_values.append(v)

                merged_k = torch.cat(layer_keys, dim=0)
                merged_v = torch.cat(layer_values, dim=0)
                merged_past_kvs.append((merged_k, merged_v))

            # 创建 attention_mask 以处理变长序列
            attention_mask = torch.zeros((batch_size, max_seq_len + 1), dtype=torch.long, device=self.device)
            for i, seq_len in enumerate(request_num_tokens):
                attention_mask[i, -(seq_len + 1):] = 1

            # 将 tuple 转换为 DynamicCache
            from transformers import DynamicCache
            cache = DynamicCache()
            for layer_idx, layer_kv in enumerate(merged_past_kvs):
                cache.update(layer_kv[0], layer_kv[1], layer_idx=layer_idx)

            with torch.inference_mode():
                out = self.model(
                    input_ids=inp,
                    past_key_values=cache,
                    attention_mask=attention_mask,
                    use_cache=True
                )

            logits = out.logits[:, -1, :]
            next_ids = logits.argmax(dim=-1).tolist()

            # 处理每个请求的输出
            for i, req in enumerate(valid_requests):
                next_id = next_ids[i]
                self._request_output_ids.setdefault(req.request_id, []).append(next_id)

                lifecycle = self._request_lifecycle.get(req.request_id)
                if lifecycle is not None and lifecycle.first_token_ts is None:
                    lifecycle.first_token_ts = time.perf_counter()

                num_computed = req.num_computed
                new_len = num_computed + 1
                block_ids = self._request_blocks[req.request_id]

                if new_len > len(block_ids) * self.kv_manager.allocator.block_size:
                    extra = self.kv_manager.allocator.allocate(1)
                    if extra:
                        block_ids = block_ids + extra
                        self._request_blocks[req.request_id] = block_ids

                # 提取该请求的新 KV
                req_past_kv = []
                for layer_kv in out.past_key_values:
                    k, v = layer_kv
                    req_k = k[i:i+1, :, -1:, :]  # 只取新生成的 token 的 KV
                    req_v = v[i:i+1, :, -1:, :]
                    req_past_kv.append((req_k, req_v))

                self.kv_manager.scatter_past_key_values(
                    tuple(req_past_kv),
                    block_ids,
                    start_idx=num_computed,
                )
                self.scheduler.update_after_decode(req.request_id, 1)

                if next_id in eos_set:
                    self._finalize_request(req, next_id, eos_set)

    def _finalize_request(self, req: ScheduledRequest, next_id: int, eos_set: set) -> None:
        """完成请求并生成最终结果。"""
        req.num_computed = len(req.token_ids) + req.max_new_tokens
        text = self.tokenizer.decode(
            self._request_output_ids[req.request_id],
            skip_special_tokens=True,
        )
        finish_ts = time.perf_counter()
        lifecycle = self._request_lifecycle.get(req.request_id)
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

            # 动态调整 batch size（基于 GPU 利用率）
            if self.enable_dynamic_batching and self.dynamic_batching is not None:
                has_prefill = len(out.prefill_requests) > 0
                has_decode = len(out.decode_requests) > 0
                self.dynamic_batching.adjust_batch_sizes(
                    prefill_active=has_prefill,
                    decode_active=has_decode,
                )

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

    def get_dynamic_batching_stats(self) -> Optional[dict]:
        """获取动态批处理统计信息。"""
        if self.enable_dynamic_batching and self.dynamic_batching is not None:
            return self.dynamic_batching.get_stats()
        return None

    def cleanup(self) -> None:
        """清理资源。"""
        if self.enable_dynamic_batching and self.dynamic_batching is not None:
            self.dynamic_batching.cleanup()
