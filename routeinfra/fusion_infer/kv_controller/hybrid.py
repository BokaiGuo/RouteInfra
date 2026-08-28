# SPDX-License-Identifier: Apache-2.0
"""
混合 KV 存储：远程 KV + 本地缓存，互补实现性能最大化。

互补策略：
- match: max(远程.matched_len, 本地.matched_len)
- get_past_key_values: 远程优先，本地回退
- put_back: 远程命中后写入本地，下次同 prefix 本地命中（免网络）
"""

from __future__ import annotations

from typing import Any, List, Optional

from routeinfra.fusion_infer.kv_controller.base import (
    AsyncHandle,
    BlockSpec,
    KVStoreAdapter,
    MatchPlan,
    WaitPolicy,
    WaitResult,
)


class HybridKVStoreAdapter(KVStoreAdapter):
    """
    远程 KV + 本地缓存 混合适配器。

    - match: 取较大 matched_len，双路复用
    - prefetch: 远程主路（本地立即可用无需 prefetch）
    - wait: 以远程为准
    - get_past_key_values: 远程优先，本地回退
    - put_back: 远程返回的 KV 写入本地，后续同 prefix 本地命中
    """

    def __init__(
        self,
        flexkv: KVStoreAdapter,  # 远程 KV 适配器，保留参数名兼容
        local_cache: "KVStoreAdapter",  # noqa: F821
        use_put_back: bool = True,
    ) -> None:
        self.flexkv = flexkv  # 远程 KV
        self.local_cache = local_cache
        self.use_put_back = use_put_back

    def match(self, scope: str, token_ids: List[int]) -> MatchPlan:
        plan_f = self.flexkv.match(scope, token_ids)
        plan_l = self.local_cache.match(scope, token_ids)
        if plan_f.matched_len >= plan_l.matched_len:
            plan = plan_f
        else:
            plan = plan_l
        plan._flexkv_plan = plan_f  # type: ignore[attr-defined]
        plan._local_plan = plan_l  # type: ignore[attr-defined]
        plan._matched_token_ids = token_ids[: plan.matched_len]  # type: ignore[attr-defined]
        return plan

    def prefetch(self, plan: MatchPlan) -> AsyncHandle:
        plan_f = getattr(plan, "_flexkv_plan", plan)
        plan_l = getattr(plan, "_local_plan", plan)
        local_len = int(getattr(plan_l, "matched_len", 0) or 0)
        remote_len = int(getattr(plan_f, "matched_len", 0) or 0)

        if remote_len <= 0:
            handle = AsyncHandle(id="hybrid_local_ready", deadline_ts=0.0, status="done")
            handle._hybrid_plan = plan  # type: ignore[attr-defined]
            handle._hybrid_local_effective_len = local_len  # type: ignore[attr-defined]
            handle._hybrid_remote_handle = None  # type: ignore[attr-defined]
            handle._prefetch_attempted = False  # type: ignore[attr-defined]
            return handle

        handle = self.flexkv.prefetch(plan_f)
        handle._hybrid_plan = plan  # type: ignore[attr-defined]
        handle._hybrid_local_effective_len = local_len  # type: ignore[attr-defined]
        handle._hybrid_remote_handle = handle  # type: ignore[attr-defined]
        handle._prefetch_attempted = True  # type: ignore[attr-defined]
        return handle

    def wait(
        self,
        handle: AsyncHandle,
        policy: WaitPolicy,
        deadline_ts: float = 0.0,
    ) -> WaitResult:
        plan = getattr(handle, "_hybrid_plan", None)
        local_len = int(getattr(handle, "_hybrid_local_effective_len", 0) or 0)
        remote_handle = getattr(handle, "_hybrid_remote_handle", None)

        if remote_handle is None:
            if plan is not None:
                plan._hybrid_selected_source = "local" if local_len > 0 else "none"  # type: ignore[attr-defined]
                plan._hybrid_effective_len = local_len  # type: ignore[attr-defined]
                plan._hybrid_remote_timed_out = False  # type: ignore[attr-defined]
            return WaitResult(ready=local_len > 0, effective_len=local_len, timed_out=False)

        remote_result = self.flexkv.wait(remote_handle, policy, deadline_ts)
        remote_effective_len = int(remote_result.effective_len or 0)
        selected_source = "none"
        effective_len = 0

        if remote_result.ready and remote_effective_len >= local_len and remote_effective_len > 0:
            selected_source = "remote"
            effective_len = remote_effective_len
        elif local_len > 0:
            selected_source = "local"
            effective_len = local_len
        elif remote_result.ready and remote_effective_len > 0:
            selected_source = "remote"
            effective_len = remote_effective_len

        if plan is not None:
            plan._hybrid_selected_source = selected_source  # type: ignore[attr-defined]
            plan._hybrid_effective_len = effective_len  # type: ignore[attr-defined]
            plan._hybrid_remote_timed_out = remote_result.timed_out  # type: ignore[attr-defined]

        return WaitResult(
            ready=bool(remote_result.ready or local_len > 0),
            effective_len=effective_len,
            timed_out=remote_result.timed_out,
        )

    def get_past_key_values(self, plan: MatchPlan) -> Optional[Any]:
        plan_f = getattr(plan, "_flexkv_plan", plan)
        plan_l = getattr(plan, "_local_plan", plan)
        selected_source = getattr(plan, "_hybrid_selected_source", None)

        if selected_source == "local":
            pkv_local = getattr(self.local_cache, "get_past_key_values", None)
            if pkv_local is not None:
                return pkv_local(plan_l)

        pkv = getattr(self.flexkv, "get_past_key_values", None)
        if pkv is not None:
            result = pkv(plan_f)
            if result is not None:
                if self.use_put_back:
                    self._put_back_to_local(plan, result)
                return result
        pkv_local = getattr(self.local_cache, "get_past_key_values", None)
        if pkv_local is not None:
            return pkv_local(plan_l)
        return None

    def _put_back_to_local(self, plan: MatchPlan, past_key_values: Any) -> None:
        """远程 KV 命中后写入本地，下次同 prefix 本地命中。"""
        matched_ids = getattr(plan, "_matched_token_ids", None)
        effective_len = int(getattr(plan, "_hybrid_effective_len", 0) or plan.matched_len or 0)
        if not matched_ids or not past_key_values:
            return
        populate = getattr(self.local_cache, "populate", None)
        if populate is not None:
            try:
                populate(matched_ids[:effective_len], past_key_values)
            except Exception:
                pass

    def warmup_from_prefill(
        self,
        model: Any,
        tokenizer: Any,
        device: str,
        prefix_text: str,
        add_special_tokens: bool = False,
    ) -> bool:
        """Warm up the local cache so hybrid benchmarks can exercise local-only hits."""
        warmup = getattr(self.local_cache, "warmup_from_prefill", None)
        if warmup is None:
            return False
        return bool(
            warmup(
                model,
                tokenizer,
                device,
                prefix_text,
                add_special_tokens=add_special_tokens,
            )
        )


def wrap_flexkv_with_local_fallback(
    flexkv: KVStoreAdapter,
    local_cache: Optional["KVStoreAdapter"] = None,
    use_put_back: bool = True,
) -> HybridKVStoreAdapter:
    """将远程 KV 包装为 Hybrid，添加本地回退与 Put-back。"""
    if local_cache is None:
        from routeinfra.fusion_infer.kv_controller.in_memory_cache import (
            InMemoryKVCacheAdapter,
        )
        local_cache = InMemoryKVCacheAdapter()
    return HybridKVStoreAdapter(
        flexkv=flexkv,
        local_cache=local_cache,
        use_put_back=use_put_back,
    )
