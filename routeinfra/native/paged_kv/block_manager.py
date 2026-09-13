# SPDX-License-Identifier: Apache-2.0
"""
Paged KV Cache 与 Block 管理 - 原生实现。

借鉴 vLLM 的 block 管理思路：
- 固定大小的 block（每 block 若干 token）
- block 池分配/回收
- 序列与 block 的映射（block_ids）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

import torch

# Import fused operations for optimized KV cache ops
try:
    from .fused_ops import fused_gather_kv
    FUSED_OPS_AVAILABLE = True
except ImportError:
    FUSED_OPS_AVAILABLE = False


class BlockState(str, Enum):
    """Block 状态。"""
    FREE = "free"
    ALLOCATED = "allocated"
    REFERENCE = "reference"  # 被 prefix 共享引用


@dataclass
class Block:
    """单个 KV Block。"""
    block_id: int
    state: BlockState = BlockState.FREE
    ref_count: int = 0
    token_ids: Optional[tuple] = None  # 可选：缓存对应 token 的 hash 用于 prefix 匹配


@dataclass
class BlockAllocator:
    """
    Block 分配器。

    管理固定数量的 block，支持分配、释放、引用计数。
    """

    num_blocks: int
    block_size: int  # tokens per block
    num_layers: int = 32
    num_kv_heads: int = 8
    head_size: int = 128
    dtype: torch.dtype = torch.float16
    device: str = "cuda"

    def __post_init__(self) -> None:
        self._blocks: List[Block] = [
            Block(block_id=i) for i in range(self.num_blocks)
        ]
        self._free_list: List[int] = list(range(self.num_blocks))
        self._allocated: Dict[int, int] = {}  # block_id -> ref_count

    def allocate(self, num_blocks: int) -> Optional[List[int]]:
        """分配 num_blocks 个连续 block，返回 block_id 列表。"""
        if len(self._free_list) < num_blocks:
            return None
        ids = [self._free_list.pop() for _ in range(num_blocks)]
        for bid in ids:
            self._blocks[bid].state = BlockState.ALLOCATED
            self._blocks[bid].ref_count = 1
        return ids

    def free(self, block_ids: List[int]) -> None:
        """释放 block。"""
        for bid in block_ids:
            if 0 <= bid < self.num_blocks and self._blocks[bid].state != BlockState.FREE:
                self._blocks[bid].state = BlockState.FREE
                self._blocks[bid].ref_count = 0
                self._blocks[bid].token_ids = None
                if bid not in self._free_list:
                    self._free_list.append(bid)

    def add_ref(self, block_ids: List[int]) -> None:
        """增加引用计数（prefix 共享）。"""
        for bid in block_ids:
            if 0 <= bid < self.num_blocks:
                self._blocks[bid].ref_count += 1
                if self._blocks[bid].state == BlockState.ALLOCATED:
                    self._blocks[bid].state = BlockState.REFERENCE

    def release_ref(self, block_ids: List[int]) -> None:
        """减少引用计数，为 0 时释放。"""
        for bid in block_ids:
            if 0 <= bid < self.num_blocks:
                self._blocks[bid].ref_count = max(0, self._blocks[bid].ref_count - 1)
                if self._blocks[bid].ref_count == 0:
                    self._blocks[bid].state = BlockState.FREE
                    self._blocks[bid].token_ids = None
                    if bid not in self._free_list:
                        self._free_list.append(bid)

    @property
    def num_free(self) -> int:
        return len(self._free_list)

    @property
    def num_allocated(self) -> int:
        return self.num_blocks - len(self._free_list)


@dataclass
class KVCacheBlockManager:
    """
    Paged KV Cache 管理器。

    张量布局: [num_layers, num_blocks, block_size, num_kv_heads, head_size]
    K 和 V 分开存于 _k_cache, _v_cache。
    """

    allocator: BlockAllocator

    def __post_init__(self) -> None:
        self._k_cache: Optional[torch.Tensor] = None
        self._v_cache: Optional[torch.Tensor] = None
        self._initialized = False

    def init_cache(self, device: Optional[str] = None) -> None:
        """初始化 KV cache 张量。"""
        if self._initialized:
            return
        a = self.allocator
        dev = device or a.device
        # [num_layers, num_blocks, block_size, num_kv_heads, head_size]
        shape = (a.num_layers, a.num_blocks, a.block_size, a.num_kv_heads, a.head_size)
        self._k_cache = torch.zeros(shape, dtype=a.dtype, device=dev)
        self._v_cache = torch.zeros(shape, dtype=a.dtype, device=dev)
        self._initialized = True

    def blocks_to_past_key_values(
        self,
        block_ids: List[int],
        batch_size: int = 1,
        num_tokens: Optional[int] = None,
    ):
        """
        将 block 布局转换为 HuggingFace past_key_values 格式。

        Args:
            block_ids: 序列对应的 block 列表
            batch_size: batch 维度
            num_tokens: 有效 token 数，None 则为 len(block_ids)*block_size

        Returns:
            past_key_values: DynamicCache or tuple of (k, v) per layer (compatible with transformers 4.53+)
            k,v shape: [batch, num_heads, seq_len, head_dim]
        """
        if not self._initialized or self._k_cache is None or not block_ids:
            return None
        a = self.allocator
        total = len(block_ids) * a.block_size
        num_tokens = num_tokens if num_tokens is not None else total
        num_tokens = min(num_tokens, total)

        # Use fused ops if available for better performance
        if FUSED_OPS_AVAILABLE:
            past = fused_gather_kv(
                k_cache=self._k_cache,
                v_cache=self._v_cache,
                block_ids=block_ids,
                num_tokens=num_tokens,
                batch_size=batch_size,
                num_layers=a.num_layers,
                num_kv_heads=a.num_kv_heads,
                head_size=a.head_size,
                block_size=a.block_size,
            )
        else:
            # Fallback to original implementation
            past = []
            bid_t = torch.tensor(block_ids, device=self._k_cache.device, dtype=torch.long)
            if bid_t.numel() == 0:
                return None
            for layer_idx in range(a.num_layers):
                k_blocks = self._k_cache[layer_idx]  # [num_blocks, block_size, nh, hs]
                v_blocks = self._v_cache[layer_idx]
                k_gathered = k_blocks[bid_t].reshape(-1, a.num_kv_heads, a.head_size)[:num_tokens]
                v_gathered = v_blocks[bid_t].reshape(-1, a.num_kv_heads, a.head_size)[:num_tokens]
                # HF: [batch, num_heads, seq_len, head_dim]
                k_gathered = k_gathered.permute(1, 0, 2).unsqueeze(0).expand(batch_size, -1, -1, -1)
                v_gathered = v_gathered.permute(1, 0, 2).unsqueeze(0).expand(batch_size, -1, -1, -1)
                past.append((k_gathered, v_gathered))

        # Transformers 4.53+ 需要 DynamicCache 对象
        try:
            from transformers import DynamicCache
            cache = DynamicCache()
            for layer_idx, (k, v) in enumerate(past):
                cache.update(k, v, layer_idx=layer_idx)
            return cache
        except (ImportError, AttributeError, Exception):
            # 降级到 tuple (兼容旧版本)
            return tuple(past)

    def scatter_past_key_values(
        self,
        past_key_values,
        block_ids: List[int],
        start_idx: int = 0,
    ) -> None:
        """
        将 HF past_key_values 写回 block。

        支持 DynamicCache (transformers 4.53+) 和 tuple 格式。

        Args:
            past_key_values: HF 格式
            block_ids: 目标 block
            start_idx: past 中起始 token 偏移（用于部分更新）
        """
        if not self._initialized or not past_key_values:
            return

        # 转换 DynamicCache 为 tuple 格式
        try:
            from transformers import DynamicCache
            if isinstance(past_key_values, DynamicCache):
                past_key_values = past_key_values.to_legacy_cache()
        except (ImportError, AttributeError, Exception):
            pass

        a = self.allocator
        read_offset = start_idx  # 从 past 的 start_idx 开始写入 block
        for layer_idx, (k, v) in enumerate(past_key_values):
            if layer_idx >= a.num_layers:
                break
            # k,v: [batch, num_heads, seq_len, head_dim]
            # Optimize: avoid redundant .contiguous() by using proper layout
            k = k[0].permute(1, 0, 2)  # [seq_len, num_heads, head_dim] - removed .contiguous()
            v = v[0].permute(1, 0, 2)  # [seq_len, num_heads, head_dim] - removed .contiguous()
            seq_len = k.shape[0]
            tokens_to_write = seq_len - start_idx
            if tokens_to_write <= 0:
                return
            # 跳过已满的 block，定位到第一个需要写入的 block
            blocks_to_skip = start_idx // a.block_size
            block_idx = 0
            out_idx = start_idx
            for bid in block_ids:
                if block_idx < blocks_to_skip:
                    block_idx += 1
                    continue
                blk_tokens = min(a.block_size, seq_len - out_idx)
                if blk_tokens <= 0:
                    break
                self._k_cache[layer_idx, bid, :blk_tokens] = k[out_idx : out_idx + blk_tokens]
                self._v_cache[layer_idx, bid, :blk_tokens] = v[out_idx : out_idx + blk_tokens]
                out_idx += blk_tokens
                block_idx += 1

    def get_block_kv(
        self,
        block_id: int,
        layer_idx: int,
    ) -> Optional[tuple]:
        """获取某 block 在某层的 K、V 张量。"""
        if not self._initialized or self._k_cache is None:
            return None
        k = self._k_cache[layer_idx, block_id]  # [block_size, num_heads, head_size]
        v = self._v_cache[layer_idx, block_id]
        return k, v

    def copy_block(
        self,
        src_block_id: int,
        dst_block_id: int,
        layer_idx: int,
    ) -> None:
        """从 src_block 拷贝 KV 到 dst_block。"""
        if not self._initialized:
            return
        self._k_cache[layer_idx, dst_block_id].copy_(self._k_cache[layer_idx, src_block_id])
        self._v_cache[layer_idx, dst_block_id].copy_(self._v_cache[layer_idx, src_block_id])

    @property
    def cache_tensor(self) -> Optional[tuple]:
        """返回 (k_cache, v_cache)。"""
        if self._k_cache is None:
            return None
        return self._k_cache, self._v_cache
