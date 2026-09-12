# SPDX-License-Identifier: Apache-2.0
"""
Paged KV Cache 适配器 - 对接 KVCacheBlockManager。

实现 KVStoreAdapter，将 block 布局与 HF past_key_values 打通。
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
from routeinfra.native.paged_kv import BlockAllocator, KVCacheBlockManager


class PagedKVCacheAdapter(KVStoreAdapter):
    """
    基于 KVCacheBlockManager 的 Paged KV 缓存。

    通过 blocks_to_past_key_values 将 block 布局转为 HF 格式，
    供 model(input_ids, past_key_values=..., use_cache=True) 使用。
    """

    def __init__(
        self,
        num_blocks: int = 128,  # 降低到 128 避免 OOM (512 blocks * 16 tokens * 32 layers * 8 heads * 128 head_size * 2 bytes = 512MB per KV)
        block_size: int = 16,
        num_layers: int = 32,
        num_kv_heads: int = 8,
        head_size: int = 128,
    ) -> None:
        allocator = BlockAllocator(
            num_blocks=num_blocks,
            block_size=block_size,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
        )
        self.manager = KVCacheBlockManager(allocator=allocator)
        # (scope, tuple(token_ids[:matched])) -> block_ids
        self._block_assignments: dict = {}
        self._handle_counter = 0

    def init_cache(self, device: Optional[str] = None) -> None:
        """初始化 KV 张量。"""
        self.manager.init_cache(device)

    def register(self, scope: str, token_ids: List[int], block_ids: List[int]) -> None:
        """注册 prefix 的 block 分配，供 match 使用。"""
        key = (scope, tuple(token_ids))
        self._block_assignments[key] = block_ids

    def match(self, scope: str, token_ids: List[int]) -> MatchPlan:
        """匹配最长已注册 prefix，返回对应 block_ids。"""
        for length in range(len(token_ids), 0, -1):
            prefix = tuple(token_ids[:length])
            key = (scope, prefix)
            block_ids = self._block_assignments.get(key)
            if block_ids is not None:
                matched = min(
                    len(block_ids) * self.manager.allocator.block_size,
                    len(token_ids),
                )
                blocks = [
                    BlockSpec(
                        block_id=f"{scope}:{i}",
                        valid_len=self.manager.allocator.block_size,
                        start_token_idx=i * self.manager.allocator.block_size,
                        end_token_idx=(i + 1) * self.manager.allocator.block_size,
                    )
                    for i in range(len(block_ids))
                ]
                plan = MatchPlan(matched_len=matched, blocks=blocks, tier="gpu")
                plan._block_ids = block_ids  # type: ignore[attr-defined]
                return plan
        return MatchPlan(matched_len=0, blocks=[], tier="gpu")

    def prefetch(self, plan: MatchPlan) -> AsyncHandle:
        """Paged KV 已在本进程，无需 prefetch。"""
        self._handle_counter += 1
        return AsyncHandle(id=f"paged_{self._handle_counter}", deadline_ts=0.0, status="done")

    def wait(
        self,
        handle: AsyncHandle,
        policy: WaitPolicy,
        deadline_ts: float = 0.0,
    ) -> WaitResult:
        return WaitResult(ready=True)

    def get_past_key_values(self, plan: MatchPlan) -> Optional[Any]:
        """将 block 转为 HF past_key_values。"""
        block_ids = getattr(plan, "_block_ids", None)
        if block_ids is None:
            return None
        return self.manager.blocks_to_past_key_values(
            block_ids,
            batch_size=1,
            num_tokens=plan.matched_len,
        )

    def allocate_blocks(self, num_tokens: int) -> Optional[List[int]]:
        """为新区间分配 block。"""
        bs = self.manager.allocator.block_size
        n = (num_tokens + bs - 1) // bs
        return self.manager.allocator.allocate(n)

    def scatter_past_key_values(
        self,
        past_key_values: Any,
        block_ids: List[int],
        start_idx: int = 0,
    ) -> None:
        """将 model 输出的 past_key_values 写回 block。"""
        self.manager.scatter_past_key_values(past_key_values, block_ids, start_idx)

    def free_blocks(self, block_ids: List[int]) -> None:
        """释放 block。"""
        self.manager.allocator.free(block_ids)

    def populate(
        self,
        token_ids: List[int],
        past_key_values: Any,
        scope: str = "default",
    ) -> None:
        """Put-back：将远程 KV 返回的 KV 写入 block 并注册，供 match 复用。"""
        if not token_ids or past_key_values is None:
            return
        block_ids = self.allocate_blocks(len(token_ids))
        if block_ids is None:
            return
        self.scatter_past_key_values(past_key_values, block_ids, start_idx=0)
        self.register(scope, token_ids, block_ids)

    def warmup_from_prefill(
        self,
        model: Any,
        tokenizer: Any,
        device: str,
        prefix_text: str,
        add_special_tokens: bool = False,
        scope: str = "default",
    ) -> bool:
        """
        运行 prefill 并 scatter 到 block，注册供 match 使用。

        Returns:
            True 若成功。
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
        block_ids = self.allocate_blocks(len(prefix_ids))
        if block_ids is None:
            return False
        self.init_cache(device)
        try:
            import torch

            inp = input_ids.to(device)
            with torch.inference_mode():
                out = model(input_ids=inp, use_cache=True)
            self.scatter_past_key_values(out.past_key_values, block_ids, start_idx=0)
            self.register(scope, prefix_ids, block_ids)
            return True
        except Exception:
            self.free_blocks(block_ids)
            return False
