# SPDX-License-Identifier: Apache-2.0
"""Attention 实现 - FlashAttention 集成与原生实现。"""

from .flash_attn import resolve_flash_attention, is_flash_attention_available
from .flash_attn_native import (
    flash_attention_forward,
    FlashAttentionNative,
    is_flash_attention_native_available,
)

__all__ = [
    "resolve_flash_attention",
    "is_flash_attention_available",
    "flash_attention_forward",
    "FlashAttentionNative",
    "is_flash_attention_native_available",
]
