# SPDX-License-Identifier: Apache-2.0
"""
SGLang 原生引擎 - 与 vLLM 互补，性能最大化。

互补设计：
- SGLang RadixAttention：token 级 RadixTree、partial prefix 匹配、prefix_chain 调度
- vLLM PagedAttention：block 级管理、length_asc 减少 padding

互补策略：
- 共享 prefix 多（多轮对话、RAG）：SGLang 路径
- 长度差异大、批次吞吐：vLLM 路径
- 混合：length_asc_prefix_chain（先按长度分组，组内 prefix_chain）
"""

from __future__ import annotations

from .fusion_infer import FusionInferEngine
from .registry import register_engine


# SGLang 默认优化（RadixAttention 风格）
SGLANG_DEFAULT_EXTRA = {
    "schedule_policy": "prefix_chain",  # SGLang RadixAttention 风格
    "use_pin_memory_input": True,
    "use_in_memory_kv_cache": True,
    "prefetch_min_tokens": 32,
}


@register_engine("sglang")
class SGLangNativeEngine(FusionInferEngine):
    """
    SGLang 原生引擎 - RadixAttention 风格，与 vLLM 互补。

    SGLang 路径：prefix_chain + RadixTree + warmup
    vLLM 路径（native_vllm）：length_asc + Paged KV
    互补模式：schedule_policy=length_asc_prefix_chain
    """

    engine_name = "sglang"

    def __init__(self, config):
        super().__init__(config)
        extra = getattr(config, "extra", None) or {}
        for k, v in SGLANG_DEFAULT_EXTRA.items():
            if k not in extra:
                extra[k] = v
        config.extra = extra

    def _create_local_kv_cache(self):
        """SGLang RadixAttention：RadixTree token 级 prefix 匹配。"""
        from routeinfra.fusion_infer.kv_controller.radix_tree_cache import (
            RadixTreeKVCacheAdapter,
        )
        extra = getattr(self.config, "extra", None) or {}
        return RadixTreeKVCacheAdapter(
            block_size=extra.get("sglang_radix_block_size", 16),
        )
