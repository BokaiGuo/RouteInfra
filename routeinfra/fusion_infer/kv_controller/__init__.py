# SPDX-License-Identifier: Apache-2.0
"""KV 控制面 - 统一 KV 缓存对接与 Prefetch 策略。"""

from routeinfra.fusion_infer.kv_controller.base import (
    AsyncHandle,
    BlockSpec,
    KVStoreAdapter,
    MatchPlan,
    PrefetchPolicy,
    WaitPolicy,
    WaitResult,
)
from routeinfra.fusion_infer.kv_controller.remote_kv import RemoteKVAdapter, FlexKVAdapter
from routeinfra.fusion_infer.kv_controller.hybrid import HybridKVStoreAdapter
from routeinfra.fusion_infer.kv_controller.in_memory_cache import InMemoryKVCacheAdapter
from routeinfra.fusion_infer.kv_controller.mock_remote import (
    MockRemoteKVBehavior,
    MockRemoteKVService,
    clear_mock_remote_kv_services,
    get_mock_remote_kv_service,
    register_mock_remote_kv_service,
)
from routeinfra.fusion_infer.kv_controller.radix_tree_cache import RadixTreeKVCacheAdapter

try:
    from routeinfra.native.kv_cache import KVCacheNativeAdapter
except ImportError:
    KVCacheNativeAdapter = None  # type: ignore[misc, assignment]

from routeinfra.fusion_infer.kv_controller.layout import BLOCK_SIZE, BlockMeta, make_block_ids, map_blocks_to_slots, reserve_slots_for_prefix
from routeinfra.fusion_infer.kv_controller.paged_kv_cache import PagedKVCacheAdapter

__all__ = [
    "KVStoreAdapter",
    "RemoteKVAdapter",
    "FlexKVAdapter",
    "KVCacheNativeAdapter",
    "HybridKVStoreAdapter",
    "InMemoryKVCacheAdapter",
    "MockRemoteKVBehavior",
    "MockRemoteKVService",
    "register_mock_remote_kv_service",
    "get_mock_remote_kv_service",
    "clear_mock_remote_kv_services",
    "PagedKVCacheAdapter",
    "RadixTreeKVCacheAdapter",
    "MatchPlan",
    "BlockSpec",
    "AsyncHandle",
    "WaitResult",
    "WaitPolicy",
    "PrefetchPolicy",
    "BLOCK_SIZE",
    "BlockMeta",
    "make_block_ids",
    "map_blocks_to_slots",
    "reserve_slots_for_prefix",
]
