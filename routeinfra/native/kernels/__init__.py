# SPDX-License-Identifier: Apache-2.0
"""
Custom CUDA kernels for optimized inference operations.

This module provides high-performance kernel implementations:
- Triton kernels for fused KV cache operations
- PyTorch fallback implementations for compatibility
- Automatic kernel selection based on hardware support
"""

from __future__ import annotations

# Check Triton availability
try:
    import triton
    import triton.language as tl
    TRITON_AVAILABLE = True
except ImportError:
    TRITON_AVAILABLE = False

from routeinfra.native.kernels.triton_ops import (
    fused_kv_gather_triton,
    fused_attention_triton,
)
from routeinfra.native.kernels.fallback import (
    fused_kv_gather_pytorch,
    fused_attention_pytorch,
)

__all__ = [
    "TRITON_AVAILABLE",
    "fused_kv_gather_triton",
    "fused_kv_gather_pytorch",
    "fused_attention_triton",
    "fused_attention_pytorch",
    "fused_kv_gather",
    "fused_attention",
]


def fused_kv_gather(*args, **kwargs):
    """
    Fused KV gather operation with automatic backend selection.

    Uses Triton kernel if available, otherwise falls back to PyTorch.
    """
    if TRITON_AVAILABLE:
        return fused_kv_gather_triton(*args, **kwargs)
    else:
        return fused_kv_gather_pytorch(*args, **kwargs)


def fused_attention(*args, **kwargs):
    """
    Fused attention operation with automatic backend selection.

    Uses Triton kernel if available, otherwise falls back to PyTorch.
    """
    if TRITON_AVAILABLE:
        return fused_attention_triton(*args, **kwargs)
    else:
        return fused_attention_pytorch(*args, **kwargs)
