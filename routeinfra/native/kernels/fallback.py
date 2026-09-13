# SPDX-License-Identifier: Apache-2.0
"""
PyTorch fallback implementations for kernels.

This module provides pure PyTorch implementations that serve as:
1. Fallbacks when Triton is not available
2. Reference implementations for correctness validation
3. CPU-compatible alternatives

Performance characteristics:
- Slower than Triton kernels but still optimized
- Compatible with all PyTorch backends (CPU, CUDA, ROCm, MPS)
- Matches v0.2.0 fused_ops.py performance
"""

from __future__ import annotations

from typing import List, Tuple

import torch


def fused_kv_gather_pytorch(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_ids: List[int],
    num_tokens: int,
    batch_size: int,
    num_layers: int,
    num_kv_heads: int,
    head_size: int,
    block_size: int,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """
    PyTorch-based fused KV gather operation.

    This is the v0.2.0 fused implementation, kept as fallback.

    Args:
        k_cache: [num_layers, num_blocks, block_size, num_heads, head_size]
        v_cache: [num_layers, num_blocks, block_size, num_heads, head_size]
        block_ids: List of block IDs to gather
        num_tokens: Number of tokens to extract
        batch_size: Batch size for output
        num_layers: Number of transformer layers
        num_kv_heads: Number of KV attention heads
        head_size: Dimension of each attention head
        block_size: Tokens per block

    Returns:
        List of (k, v) tuples per layer, shape [batch, num_heads, seq_len, head_dim]
    """
    device = k_cache.device

    # Handle empty block_ids
    if not block_ids or num_tokens == 0:
        # Return empty tensors with correct shape
        past = []
        for layer_idx in range(num_layers):
            k_out = torch.empty((batch_size, num_kv_heads, 0, head_size), device=device, dtype=k_cache.dtype)
            v_out = torch.empty((batch_size, num_kv_heads, 0, head_size), device=device, dtype=v_cache.dtype)
            past.append((k_out, v_out))
        return past

    bid_t = torch.tensor(block_ids, device=device, dtype=torch.long)

    past = []
    for layer_idx in range(num_layers):
        # Gather blocks: [num_selected_blocks, block_size, num_heads, head_size]
        k_blocks = k_cache[layer_idx][bid_t]
        v_blocks = v_cache[layer_idx][bid_t]

        # Reshape to [total_tokens, num_heads, head_size] and slice
        k_flat = k_blocks.reshape(-1, num_kv_heads, head_size)[:num_tokens]
        v_flat = v_blocks.reshape(-1, num_kv_heads, head_size)[:num_tokens]

        # Fused permute + unsqueeze + expand
        # Target: [batch, num_heads, seq_len, head_dim]
        k_out = k_flat.permute(1, 0, 2).unsqueeze(0)
        v_out = v_flat.permute(1, 0, 2).unsqueeze(0)

        if batch_size > 1:
            k_out = k_out.expand(batch_size, -1, -1, -1)
            v_out = v_out.expand(batch_size, -1, -1, -1)

        past.append((k_out, v_out))

    return past


def fused_attention_pytorch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
) -> torch.Tensor:
    """
    PyTorch-based fused attention using SDPA.

    Uses PyTorch's scaled_dot_product_attention which automatically
    dispatches to the best available backend (FlashAttention, xFormers, etc.)

    Args:
        q: Query tensor [batch, num_heads, seq_len, head_dim]
        k: Key tensor [batch, num_heads, seq_len, head_dim]
        v: Value tensor [batch, num_heads, seq_len, head_dim]
        causal: Whether to use causal masking

    Returns:
        Attention output [batch, num_heads, seq_len, head_dim]
    """
    return torch.nn.functional.scaled_dot_product_attention(
        q, k, v,
        is_causal=causal,
    )
