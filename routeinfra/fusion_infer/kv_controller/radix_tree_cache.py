# SPDX-License-Identifier: Apache-2.0
"""
Radix Tree KV 缓存 - 基于 native.prefix.RadixTreeCache。

实现 KVStoreAdapter，使用原生 RadixTreeCache 做 prefix 匹配，
存储 HF 格式 past_key_values 供 decode-only 注入。
"""

from __future__ import annotations

from typing import Any, Dict, List

from routeinfra.fusion_infer.kv_controller.base import (
    AsyncHandle,
    BlockSpec,
    KVStoreAdapter,
    MatchPlan,
    WaitPolicy,
    WaitResult,
)
from routeinfra.native.prefix import RadixTreeCache, PrefixMatchResult


class RadixTreeKVCacheAdapter(KVStoreAdapter):
    """
    基于 RadixTreeCache 的 KV 缓存适配器。

    使用原生 prefix 匹配，存储 past_key_values。
    """

    def __init__(self, block_size: int = 16) -> None:
        self._radix = RadixTreeCache(block_size=block_size)
        self._cache: Dict[tuple, Any] = {}  # token_tuple -> past_key_values
        self._handle_counter = 0

    def populate(self, token_ids: List[int], past_key_values: Any) -> None:
        """预填充：将 prefix 的 KV 存入。"""
        if not token_ids or past_key_values is None:
            return
        key = tuple(token_ids)
        self._cache[key] = past_key_values
        num_blocks = (len(token_ids) + self._radix.block_size - 1) // self._radix.block_size
        self._radix.insert(token_ids, list(range(num_blocks)))

    def match(self, scope: str, token_ids: List[int]) -> MatchPlan:
        """匹配最长已缓存 prefix。"""
        result = self._radix.match(token_ids)
        if result.matched_len == 0:
            return MatchPlan(matched_len=0, blocks=[], tier="gpu")
        key = result.cache_key or tuple(token_ids[:result.matched_len])
        blocks = [
            BlockSpec(
                block_id=f"{scope}:0:{result.matched_len}",
                valid_len=result.matched_len,
                start_token_idx=0,
                end_token_idx=result.matched_len,
            )
        ]
        plan = MatchPlan(matched_len=result.matched_len, blocks=blocks, tier="gpu")
        plan._cache_key = key  # type: ignore[attr-defined]
        return plan

    def prefetch(self, plan: MatchPlan) -> AsyncHandle:
        """内存缓存无需 prefetch。"""
        self._handle_counter += 1
        return AsyncHandle(id=f"radix_{self._handle_counter}", deadline_ts=0.0, status="done")

    def wait(
        self,
        handle: AsyncHandle,
        policy: WaitPolicy,
        deadline_ts: float = 0.0,
    ) -> WaitResult:
        return WaitResult(ready=True)

    def get_past_key_values(self, plan: MatchPlan) -> Any:
        """返回 HF 格式 past_key_values。"""
        key = getattr(plan, "_cache_key", None)
        if key is None:
            return None
        return self._cache.get(key)

    def warmup_from_prefill(
        self,
        model: Any,
        tokenizer: Any,
        device: str,
        prefix_text: str,
        add_special_tokens: bool = False,
    ) -> bool:
        """运行 prefill 并缓存 KV。"""
        if model is None or tokenizer is None:
            return False
        enc = tokenizer(prefix_text, return_tensors="pt", add_special_tokens=add_special_tokens)
        input_ids = enc["input_ids"]
        prefix_ids = input_ids[0].tolist() if hasattr(input_ids, "tolist") else list(input_ids[0])
        if not prefix_ids:
            return False
        try:
            import torch
            inp = input_ids.to(device)
            with torch.inference_mode():
                out = model(input_ids=inp, use_cache=True)
            self.populate(prefix_ids, out.past_key_values)
            return True
        except Exception:
            return False
