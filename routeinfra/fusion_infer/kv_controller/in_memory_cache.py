# SPDX-License-Identifier: Apache-2.0
"""
内存 KV 缓存适配器。

支持 get_past_key_values，用于 decode-only 加速。
通过 warmup 预填充 prefix 的 KV，供共享 prefix 请求复用。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from routeinfra.fusion_infer.kv_controller.base import (
    AsyncHandle,
    BlockSpec,
    KVStoreAdapter,
    MatchPlan,
    WaitPolicy,
    WaitResult,
)


class InMemoryKVCacheAdapter(KVStoreAdapter):
    """
    内存 KV 缓存，支持 get_past_key_values。

    通过 warmup(prefix_token_ids, past_key_values) 预填充，或由 FusionEngine
    调用 warmup_from_prefill(model, tokenizer, prefix_text) 自动预填充。
    """

    def __init__(self) -> None:
        # cache_key = tuple(prefix_token_ids) -> past_key_values (HF 格式)
        self._cache: Dict[tuple, Any] = {}
        self._handle_counter = 0

    def populate(self, prefix_token_ids: List[int], past_key_values: Any) -> None:
        """预填充缓存：将 prefix 的 KV 存入。"""
        if not prefix_token_ids or past_key_values is None:
            return
        key = tuple(prefix_token_ids)
        self._cache[key] = past_key_values

    def match(self, scope: str, token_ids: List[int]) -> MatchPlan:
        """匹配最长已缓存 prefix。"""
        for k in range(len(token_ids), 0, -1):
            prefix = tuple(token_ids[:k])
            if prefix in self._cache:
                plan = MatchPlan(
                    matched_len=k,
                    blocks=[
                        BlockSpec(
                            block_id=f"{scope}:0:{k}",
                            valid_len=k,
                            start_token_idx=0,
                            end_token_idx=k,
                        )
                    ],
                    tier="gpu",
                )
                plan._cache_key = prefix  # type: ignore[attr-defined]
                return plan
        return MatchPlan(matched_len=0, blocks=[], tier="gpu")

    def prefetch(self, plan: MatchPlan) -> AsyncHandle:
        """内存缓存无需 prefetch。"""
        self._handle_counter += 1
        return AsyncHandle(id=f"inmem_{self._handle_counter}", deadline_ts=0.0, status="done")

    def wait(
        self,
        handle: AsyncHandle,
        policy: WaitPolicy,
        deadline_ts: float = 0.0,
    ) -> WaitResult:
        """内存缓存立即可用。"""
        return WaitResult(ready=True)

    def get_past_key_values(self, plan: MatchPlan) -> Optional[Any]:
        """返回 HF 格式 past_key_values，供 decode-only 注入。"""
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
        """
        运行 prefill 并缓存 KV。供 FusionEngine 调用。

        Returns:
            True 若成功缓存。
        """
        if model is None or tokenizer is None:
            return False
        enc = tokenizer(
            prefix_text,
            return_tensors="pt",
            add_special_tokens=add_special_tokens,
        )
        input_ids = enc["input_ids"]
        if hasattr(input_ids, "tolist"):
            prefix_ids = input_ids[0].tolist()
        else:
            prefix_ids = list(input_ids[0])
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
