# SPDX-License-Identifier: Apache-2.0
"""
Mooncake 原生引擎 - 与 FlexKV 互补，性能最大化。

互补设计：
- 远程 KV：分布式 KV 传输、跨节点 prefix 复用（依赖 Mooncake RDMA）
- Mooncake Native：单机 KV-centric 调度、Paged KV、RadixTree prefix 复用

互补策略：
- 单机：length_asc/prefix_chain + RadixTree + warmup
- 多机：Hybrid(远程 KV + Mooncake) + Put-back（远程命中写入本地）
"""

from __future__ import annotations

from .fusion_infer import FusionInferEngine
from .registry import register_engine


# Mooncake 默认优化（单机性能最大化）
MOONCAKE_DEFAULT_EXTRA = {
    "schedule_policy": "length_asc",  # KV-centric，减少 padding
    "use_pin_memory_input": True,
    "use_in_memory_kv_cache": True,
    "prefetch_min_tokens": 32,
    "use_flexkv_put_back": True,  # 远程命中后写入本地（兼容）
}


@register_engine("mooncake")
class MooncakeNativeEngine(FusionInferEngine):
    """
    Mooncake 原生引擎 - 与远程 KV 互补，追求性能最大化。

    单机：length_asc + RadixTree + pin_memory
    多机：remote_kv_endpoint + use_flexkv_put_back（远程命中写入本地）
    可选：use_paged_kv、schedule_policy=prefix_chain
    """

    engine_name = "mooncake"

    def __init__(self, config):
        super().__init__(config)
        extra = getattr(config, "extra", None) or {}
        for k, v in MOONCAKE_DEFAULT_EXTRA.items():
            if k not in extra:
                extra[k] = v
        config.extra = extra

    def _create_local_kv_cache(self):
        """Mooncake 本地缓存：RadixTree 或 Paged KV，均支持 populate(put_back)。"""
        extra = getattr(self.config, "extra", None) or {}
        if extra.get("use_paged_kv"):
            from routeinfra.fusion_infer.kv_controller.paged_kv_cache import (
                PagedKVCacheAdapter,
            )
            return PagedKVCacheAdapter(
                num_blocks=extra.get("paged_kv_num_blocks", 512),
                block_size=extra.get("paged_kv_block_size", 16),
                num_layers=extra.get("paged_kv_num_layers", 32),
                num_kv_heads=extra.get("paged_kv_num_kv_heads", 8),
                head_size=extra.get("paged_kv_head_size", 128),
            )
        from routeinfra.fusion_infer.kv_controller.radix_tree_cache import (
            RadixTreeKVCacheAdapter,
        )
        return RadixTreeKVCacheAdapter(block_size=16)
