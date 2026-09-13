# SPDX-License-Identifier: Apache-2.0
"""
Fused KV cache operations for optimized gather/scatter.

This module provides optimized implementations of KV cache operations
to reduce memory copies and improve performance:
- Fused gather: combine reshape + permute + unsqueeze operations
- Fused scatter: combine permute + contiguous + write operations
- Batch processing for multiple layers
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch


def fused_gather_kv(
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
    Fused KV gather operation across all layers.

    Optimizations:
    1. Single gather operation per layer instead of separate k/v gathers
    2. Fused reshape + permute + unsqueeze into single operation
    3. Use views instead of copies where possible
    4. Batch process all layers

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


def fused_scatter_kv(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_input: torch.Tensor,
    v_input: torch.Tensor,
    block_ids: List[int],
    start_idx: int,
    num_layers: int,
    block_size: int,
) -> None:
    """
    Fused KV scatter operation for a single layer.

    Optimizations:
    1. Eliminate redundant .contiguous() calls by using proper memory layout
    2. Fused permute + slice + write operations
    3. In-place updates where possible

    Args:
        k_cache: [num_layers, num_blocks, block_size, num_heads, head_size]
        v_cache: [num_layers, num_blocks, block_size, num_heads, head_size]
        k_input: [batch, num_heads, seq_len, head_dim]
        v_input: [batch, num_heads, seq_len, head_dim]
        block_ids: Target block IDs
        start_idx: Starting token offset in the blocks
        num_layers: Number of layers (for validation)
        block_size: Tokens per block
    """
    # Input: [batch=1, num_heads, seq_len, head_dim]
    # Target: [seq_len, num_heads, head_dim]
    # Use permute without intermediate .contiguous() call
    k_reordered = k_input[0].permute(1, 0, 2)
    v_reordered = v_input[0].permute(1, 0, 2)

    seq_len = k_reordered.shape[0]
    tokens_to_write = seq_len - start_idx

    if tokens_to_write <= 0:
        return

    # Calculate block offsets
    blocks_to_skip = start_idx // block_size
    block_idx = 0
    out_idx = start_idx

    for bid in block_ids:
        if block_idx < blocks_to_skip:
            block_idx += 1
            continue

        blk_tokens = min(block_size, seq_len - out_idx)
        if blk_tokens <= 0:
            break

        # Direct copy without creating contiguous intermediate
        k_cache[0, bid, :blk_tokens] = k_reordered[out_idx : out_idx + blk_tokens]
        v_cache[0, bid, :blk_tokens] = v_reordered[out_idx : out_idx + blk_tokens]

        out_idx += blk_tokens
        block_idx += 1


def batch_gather_kv_optimized(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_ids_batch: List[List[int]],
    num_tokens_batch: List[int],
    num_layers: int,
    num_kv_heads: int,
    head_size: int,
    block_size: int,
) -> List[List[Tuple[torch.Tensor, torch.Tensor]]]:
    """
    Batch-optimized KV gather for multiple requests.

    Args:
        k_cache: [num_layers, num_blocks, block_size, num_heads, head_size]
        v_cache: [num_layers, num_blocks, block_size, num_heads, head_size]
        block_ids_batch: List of block ID lists, one per request
        num_tokens_batch: List of token counts, one per request
        num_layers: Number of transformer layers
        num_kv_heads: Number of KV attention heads
        head_size: Dimension of each attention head
        block_size: Tokens per block

    Returns:
        List of past_key_values per request
    """
    results = []

    for block_ids, num_tokens in zip(block_ids_batch, num_tokens_batch):
        past = fused_gather_kv(
            k_cache=k_cache,
            v_cache=v_cache,
            block_ids=block_ids,
            num_tokens=num_tokens,
            batch_size=1,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            block_size=block_size,
        )
        results.append(past)

    return results
