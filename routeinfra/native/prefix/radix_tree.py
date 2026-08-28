# SPDX-License-Identifier: Apache-2.0
"""
Prefix Matching - Radix Tree 原生实现。

基于 token 序列的 prefix 匹配，用于 KV cache 复用。
纯 Python 实现，不依赖外部 C++ radix tree。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class PrefixMatchResult:
    """Prefix 匹配结果。"""
    matched_len: int = 0
    block_ids: List[int] = field(default_factory=list)
    cache_key: Optional[tuple] = None


def _hash_tokens(token_ids: List[int]) -> int:
    """简单 hash：用于快速比较。"""
    h = 0
    for t in token_ids:
        h = (h * 31 + t) & 0x7FFFFFFF
    return h


class _RadixNode:
    """Radix Tree 节点。"""

    def __init__(
        self,
        token_ids: tuple,
        block_ids: List[int],
        is_leaf: bool = True,
    ) -> None:
        self.token_ids = token_ids
        self.block_ids = block_ids
        self.is_leaf = is_leaf
        self.children: Dict[int, _RadixNode] = {}  # hash_of_next -> child
        self.ref_count = 0

    def key_hash(self) -> int:
        return _hash_tokens(list(self.token_ids))


class RadixTreeCache:
    """
    Prefix 缓存 - Radix Tree 实现。

    按 token 序列 prefix 存储 block_ids，支持最长 prefix 匹配。
    """

    def __init__(self, block_size: int = 16) -> None:
        self.block_size = block_size
        self._root: Dict[int, _RadixNode] = {}  # hash_of_first_token -> node
        self._cache: Dict[tuple, List[int]] = {}  # token_tuple -> block_ids 快速路径

    def _tokens_to_blocks(self, token_ids: List[int]) -> int:
        """token 数量对应的 block 数。"""
        return (len(token_ids) + self.block_size - 1) // self.block_size

    def insert(
        self,
        token_ids: List[int],
        block_ids: List[int],
    ) -> None:
        """插入 token 序列与对应的 block_ids。"""
        if not token_ids or not block_ids:
            return
        key = tuple(token_ids)
        self._cache[key] = block_ids[:]
        # 同时构建 radix 路径
        for k in range(1, len(token_ids) + 1):
            prefix = tuple(token_ids[:k])
            if prefix not in self._cache:
                num_blocks = self._tokens_to_blocks(list(prefix))
                self._cache[prefix] = block_ids[:num_blocks]

    def match(self, token_ids: List[int]) -> PrefixMatchResult:
        """
        匹配最长已缓存的 prefix。

        Returns:
            PrefixMatchResult(matched_len, block_ids, cache_key)
        """
        if not token_ids:
            return PrefixMatchResult()
        for k in range(len(token_ids), 0, -1):
            prefix = tuple(token_ids[:k])
            if prefix in self._cache:
                return PrefixMatchResult(
                    matched_len=k,
                    block_ids=self._cache[prefix][:],
                    cache_key=prefix,
                )
        return PrefixMatchResult()

    def remove(self, token_ids: List[int]) -> bool:
        """移除某个 prefix 的缓存（用于 eviction）。"""
        key = tuple(token_ids)
        if key in self._cache:
            del self._cache[key]
            return True
        return False

    def __len__(self) -> int:
        return len(self._cache)
