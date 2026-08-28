# SPDX-License-Identifier: Apache-2.0
"""
推理框架原生实现模块。

提供不依赖 vLLM 等外部包的原生实现：
- paged_kv: Paged KV Cache + Block 管理
- scheduler: Continuous Batching 调度
- prefix: Prefix Matching (Radix Tree)
- attention: FlashAttention 集成
- kv_cache: KV 缓存原生（RadixTree + Block 级、多级、分布式）
"""

from .paged_kv import KVCacheBlockManager, BlockAllocator, Block, BlockState
from .prefix import RadixTreeCache, PrefixMatchResult
from .scheduler import ContinuousBatchScheduler, SchedulerOutput, ScheduledRequest
from .attention import (
    resolve_flash_attention,
    is_flash_attention_available,
    flash_attention_forward,
    FlashAttentionNative,
)
from .pipeline import PrefillDecodeEngine
from .kv_cache import KVCacheNativeAdapter

__all__ = [
    "KVCacheBlockManager",
    "BlockAllocator",
    "Block",
    "BlockState",
    "RadixTreeCache",
    "PrefixMatchResult",
    "ContinuousBatchScheduler",
    "SchedulerOutput",
    "ScheduledRequest",
    "resolve_flash_attention",
    "is_flash_attention_available",
    "flash_attention_forward",
    "FlashAttentionNative",
    "PrefillDecodeEngine",
    "KVCacheNativeAdapter",
]
