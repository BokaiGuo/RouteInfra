# SPDX-License-Identifier: Apache-2.0
"""
Block 内存池 - 用于 KV 缓存的 block 级分配与回收。

管理物理 block 的分配与回收，支持 eviction 触发。
"""

from __future__ import annotations

from typing import List, Optional


class BlockMempool:
    """
    Block 级内存池。

    分配/回收 block_id，当 free 不足时需触发 eviction。
    """

    def __init__(self, num_total_blocks: int) -> None:
        if num_total_blocks <= 0:
            raise ValueError(f"num_total_blocks must be > 0, got {num_total_blocks}")
        self.num_total_blocks = num_total_blocks
        self._free: List[int] = list(range(num_total_blocks))
        self._allocated: set = set()

    def allocate_blocks(self, num: int) -> List[int]:
        """分配 num 个 block，返回 block_id 列表；不足时抛出 RuntimeError。"""
        if num <= 0:
            return []
        if num > len(self._free):
            raise RuntimeError(
                f"Not enough free blocks: need {num}, have {len(self._free)}"
            )
        ids = [self._free.pop() for _ in range(num)]
        self._allocated.update(ids)
        return ids

    def try_allocate(self, num: int) -> Optional[List[int]]:
        """尝试分配，不足时返回 None。"""
        if num <= 0:
            return []
        if num > len(self._free):
            return None
        ids = [self._free.pop() for _ in range(num)]
        self._allocated.update(ids)
        return ids

    def recycle_blocks(self, block_ids: List[int]) -> None:
        """回收 block_id 到空闲池。"""
        for bid in block_ids:
            if bid in self._allocated:
                self._allocated.discard(bid)
                self._free.append(bid)

    def try_allocate(self, num: int) -> Optional[List[int]]:
        """尝试分配，不足时返回 None。"""
        if num <= 0:
            return []
        if num > len(self._free):
            return None
        ids = [self._free.pop() for _ in range(num)]
        self._allocated.update(ids)
        return ids

    @property
    def num_free_blocks(self) -> int:
        return len(self._free)

    @property
    def num_used_blocks(self) -> int:
        return len(self._allocated)

    def reset(self) -> None:
        """重置为全空闲。"""
        self._free = list(range(self.num_total_blocks))
        self._allocated.clear()
