# SPDX-License-Identifier: Apache-2.0
"""
Native vLLM 引擎 - 使用框架内原生实现。

集成：
- RadixTreeKVCacheAdapter / PagedKVCacheAdapter: 原生 prefix / Paged KV
- FlashAttention-2 优先，可选 use_flash_attention_native 纯 PyTorch 实现
- ContinuousBatchScheduler: 调度逻辑（PrefillDecodeEngine 使用）
- BlockAllocator / KVCacheBlockManager: Paged KV 管理
"""

from __future__ import annotations

from .fusion_infer import FusionInferEngine
from .registry import register_engine


@register_engine("native_vllm")
class NativeVLLMEngine(FusionInferEngine):
    """
    Native vLLM 风格引擎。

    支持：
    - use_paged_kv: 使用 PagedKVCacheAdapter（KVCacheBlockManager）
    - use_flash_attention_native: 使用原生 PyTorch FlashAttention（不依赖 flash-attn）
    """

    engine_name = "native_vllm"

    def _create_local_kv_cache(self):
        """根据 extra 选择 RadixTree 或 Paged KV。"""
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

    def load_model(self) -> None:
        """加载模型，可选 FlashAttention 原生替换。"""
        if getattr(self.config, "attn_implementation", None) in (None, "sdpa"):
            self.config.attn_implementation = "auto"
        super().load_model()
        extra = getattr(self.config, "extra", None) or {}
        if extra.get("use_flash_attention_native") and self._engine is not None:
            model = getattr(self._engine, "model", None)
            if model is not None:
                from routeinfra.native.attention.model_patcher import (
                    patch_model_use_flash_attention_native,
                )
                patch_model_use_flash_attention_native(model)
