# SPDX-License-Identifier: Apache-2.0
"""
Tests for fused KV cache operations.
"""

import pytest
import torch

from routeinfra.native.paged_kv.fused_ops import (
    fused_gather_kv,
    fused_scatter_kv,
    batch_gather_kv_optimized,
)


@pytest.fixture
def kv_cache_setup():
    """Setup test KV cache tensors."""
    num_layers = 4
    num_blocks = 16
    block_size = 8
    num_kv_heads = 4
    head_size = 64

    k_cache = torch.randn(
        num_layers, num_blocks, block_size, num_kv_heads, head_size,
        dtype=torch.float16,
    )
    v_cache = torch.randn(
        num_layers, num_blocks, block_size, num_kv_heads, head_size,
        dtype=torch.float16,
    )

    return {
        "k_cache": k_cache,
        "v_cache": v_cache,
        "num_layers": num_layers,
        "num_blocks": num_blocks,
        "block_size": block_size,
        "num_kv_heads": num_kv_heads,
        "head_size": head_size,
    }


def test_fused_gather_kv_single_block(kv_cache_setup):
    """Test fused gather with a single block."""
    setup = kv_cache_setup
    block_ids = [0]
    num_tokens = setup["block_size"]
    batch_size = 1

    past = fused_gather_kv(
        k_cache=setup["k_cache"],
        v_cache=setup["v_cache"],
        block_ids=block_ids,
        num_tokens=num_tokens,
        batch_size=batch_size,
        num_layers=setup["num_layers"],
        num_kv_heads=setup["num_kv_heads"],
        head_size=setup["head_size"],
        block_size=setup["block_size"],
    )

    assert len(past) == setup["num_layers"]
    for k, v in past:
        assert k.shape == (batch_size, setup["num_kv_heads"], num_tokens, setup["head_size"])
        assert v.shape == (batch_size, setup["num_kv_heads"], num_tokens, setup["head_size"])


def test_fused_gather_kv_multiple_blocks(kv_cache_setup):
    """Test fused gather with multiple blocks."""
    setup = kv_cache_setup
    block_ids = [0, 1, 2]
    num_tokens = 3 * setup["block_size"]
    batch_size = 1

    past = fused_gather_kv(
        k_cache=setup["k_cache"],
        v_cache=setup["v_cache"],
        block_ids=block_ids,
        num_tokens=num_tokens,
        batch_size=batch_size,
        num_layers=setup["num_layers"],
        num_kv_heads=setup["num_kv_heads"],
        head_size=setup["head_size"],
        block_size=setup["block_size"],
    )

    assert len(past) == setup["num_layers"]
    for k, v in past:
        assert k.shape == (batch_size, setup["num_kv_heads"], num_tokens, setup["head_size"])
        assert v.shape == (batch_size, setup["num_kv_heads"], num_tokens, setup["head_size"])


def test_fused_gather_kv_partial_tokens(kv_cache_setup):
    """Test fused gather with partial tokens (< block_size * num_blocks)."""
    setup = kv_cache_setup
    block_ids = [0, 1]
    num_tokens = setup["block_size"] + 4  # 1 full block + 4 tokens
    batch_size = 1

    past = fused_gather_kv(
        k_cache=setup["k_cache"],
        v_cache=setup["v_cache"],
        block_ids=block_ids,
        num_tokens=num_tokens,
        batch_size=batch_size,
        num_layers=setup["num_layers"],
        num_kv_heads=setup["num_kv_heads"],
        head_size=setup["head_size"],
        block_size=setup["block_size"],
    )

    assert len(past) == setup["num_layers"]
    for k, v in past:
        assert k.shape == (batch_size, setup["num_kv_heads"], num_tokens, setup["head_size"])
        assert v.shape == (batch_size, setup["num_kv_heads"], num_tokens, setup["head_size"])


def test_fused_gather_kv_batch_expansion(kv_cache_setup):
    """Test fused gather with batch_size > 1."""
    setup = kv_cache_setup
    block_ids = [0]
    num_tokens = setup["block_size"]
    batch_size = 4

    past = fused_gather_kv(
        k_cache=setup["k_cache"],
        v_cache=setup["v_cache"],
        block_ids=block_ids,
        num_tokens=num_tokens,
        batch_size=batch_size,
        num_layers=setup["num_layers"],
        num_kv_heads=setup["num_kv_heads"],
        head_size=setup["head_size"],
        block_size=setup["block_size"],
    )

    assert len(past) == setup["num_layers"]
    for k, v in past:
        assert k.shape == (batch_size, setup["num_kv_heads"], num_tokens, setup["head_size"])
        assert v.shape == (batch_size, setup["num_kv_heads"], num_tokens, setup["head_size"])


def test_fused_scatter_kv_single_layer(kv_cache_setup):
    """Test fused scatter for a single layer."""
    setup = kv_cache_setup
    block_ids = [0, 1]
    seq_len = 12
    start_idx = 0

    # Create input tensors [batch=1, num_heads, seq_len, head_dim]
    k_input = torch.randn(1, setup["num_kv_heads"], seq_len, setup["head_size"], dtype=torch.float16)
    v_input = torch.randn(1, setup["num_kv_heads"], seq_len, setup["head_size"], dtype=torch.float16)

    # Initialize cache
    k_cache = torch.zeros(1, setup["num_blocks"], setup["block_size"], setup["num_kv_heads"], setup["head_size"])
    v_cache = torch.zeros(1, setup["num_blocks"], setup["block_size"], setup["num_kv_heads"], setup["head_size"])

    fused_scatter_kv(
        k_cache=k_cache,
        v_cache=v_cache,
        k_input=k_input,
        v_input=v_input,
        block_ids=block_ids,
        start_idx=start_idx,
        num_layers=1,
        block_size=setup["block_size"],
    )

    # Verify first block is filled
    assert not torch.allclose(k_cache[0, 0], torch.zeros_like(k_cache[0, 0]))
    # Verify second block has partial data (12 - 8 = 4 tokens)
    assert not torch.allclose(k_cache[0, 1, :4], torch.zeros_like(k_cache[0, 1, :4]))


def test_batch_gather_kv_optimized(kv_cache_setup):
    """Test batch-optimized KV gather for multiple requests."""
    setup = kv_cache_setup
    block_ids_batch = [[0, 1], [2, 3], [4]]
    num_tokens_batch = [12, 16, 8]

    results = batch_gather_kv_optimized(
        k_cache=setup["k_cache"],
        v_cache=setup["v_cache"],
        block_ids_batch=block_ids_batch,
        num_tokens_batch=num_tokens_batch,
        num_layers=setup["num_layers"],
        num_kv_heads=setup["num_kv_heads"],
        head_size=setup["head_size"],
        block_size=setup["block_size"],
    )

    assert len(results) == 3
    for i, past in enumerate(results):
        assert len(past) == setup["num_layers"]
        for k, v in past:
            assert k.shape == (1, setup["num_kv_heads"], num_tokens_batch[i], setup["head_size"])
            assert v.shape == (1, setup["num_kv_heads"], num_tokens_batch[i], setup["head_size"])


def test_fused_ops_correctness_vs_naive(kv_cache_setup):
    """Verify fused ops produce same results as naive implementation."""
    setup = kv_cache_setup
    block_ids = [0, 1]
    num_tokens = 12
    batch_size = 1

    # Fused implementation
    fused_past = fused_gather_kv(
        k_cache=setup["k_cache"],
        v_cache=setup["v_cache"],
        block_ids=block_ids,
        num_tokens=num_tokens,
        batch_size=batch_size,
        num_layers=setup["num_layers"],
        num_kv_heads=setup["num_kv_heads"],
        head_size=setup["head_size"],
        block_size=setup["block_size"],
    )

    # Naive implementation (original)
    naive_past = []
    bid_t = torch.tensor(block_ids, dtype=torch.long)
    for layer_idx in range(setup["num_layers"]):
        k_blocks = setup["k_cache"][layer_idx][bid_t]
        v_blocks = setup["v_cache"][layer_idx][bid_t]
        k_gathered = k_blocks.reshape(-1, setup["num_kv_heads"], setup["head_size"])[:num_tokens]
        v_gathered = v_blocks.reshape(-1, setup["num_kv_heads"], setup["head_size"])[:num_tokens]
        k_gathered = k_gathered.permute(1, 0, 2).unsqueeze(0).expand(batch_size, -1, -1, -1)
        v_gathered = v_gathered.permute(1, 0, 2).unsqueeze(0).expand(batch_size, -1, -1, -1)
        naive_past.append((k_gathered, v_gathered))

    # Compare results
    for layer_idx in range(setup["num_layers"]):
        assert torch.allclose(fused_past[layer_idx][0], naive_past[layer_idx][0], rtol=1e-5)
        assert torch.allclose(fused_past[layer_idx][1], naive_past[layer_idx][1], rtol=1e-5)
