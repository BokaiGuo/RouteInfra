# SPDX-License-Identifier: Apache-2.0
"""
vLLM 风格引擎 - 与 SGLang 互补，推理框架内部实现。

互补设计：
- vLLM：length_asc 减少 padding、Paged/Block 级管理
- SGLang：prefix_chain、RadixTree token 级 prefix 匹配
"""

from __future__ import annotations

from .fusion_infer import FusionInferEngine
from .registry import register_engine

# vLLM 默认优化（PagedAttention 风格）
VLLM_DEFAULT_EXTRA = {
    "schedule_policy": "length_asc",  # vLLM 风格，减少 batch padding
    "use_pin_memory_input": True,
    "use_in_memory_kv_cache": True,
    "prefetch_min_tokens": 32,
}


@register_engine("vllm_style")
@register_engine("vllm_flexkv")  # 向后兼容
class VLLMStyleEngine(FusionInferEngine):
    """vLLM 风格引擎，length_asc + InMemory KV，与 SGLang 互补。"""

    engine_name = "vllm_style"

    def __init__(self, config):
        super().__init__(config)
        extra = getattr(config, "extra", None) or {}
        for k, v in VLLM_DEFAULT_EXTRA.items():
            if k not in extra:
                extra[k] = v
        config.extra = extra
