# SPDX-License-Identifier: Apache-2.0
"""
Unit tests for parallel linear layers.
"""

import os
import pytest
import torch
import torch.nn as nn

from routeinfra.native.distributed.process_group import (
    init_distributed,
    destroy_distributed,
    get_rank,
    get_world_size,
)
from routeinfra.native.distributed.tensor_parallel import (
    init_tensor_parallel,
    destroy_tensor_parallel,
    get_tensor_parallel_world_size,
)
from routeinfra.native.distributed.parallel_layers import (
    ColumnParallelLinear,
    RowParallelLinear,
)


class TestParallelLayersSingleGPU:
    """Test parallel layers in single-GPU mode."""

    def setup_method(self):
        """Setup before each test."""
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        init_distributed(world_size=1, rank=0)
        init_tensor_parallel(tp_size=1)

    def teardown_method(self):
        """Cleanup after each test."""
        destroy_tensor_parallel()
        destroy_distributed()

    def test_column_parallel_forward(self):
        """Test ColumnParallelLinear forward pass."""
        in_features = 128
        out_features = 256
        batch_size = 4
        seq_len = 16

        # Create layer
        layer = ColumnParallelLinear(
            in_features=in_features,
            out_features=out_features,
            bias=True,
        )

        # Create input
        x = torch.randn(batch_size, seq_len, in_features)

        # Forward pass
        output = layer(x)

        # Check output shape
        assert output.shape == (batch_size, seq_len, out_features)

    def test_column_parallel_no_bias(self):
        """Test ColumnParallelLinear without bias."""
        layer = ColumnParallelLinear(
            in_features=128,
            out_features=256,
            bias=False,
        )

        assert layer.bias is None

        x = torch.randn(4, 16, 128)
        output = layer(x)

        assert output.shape == (4, 16, 256)

    def test_row_parallel_forward(self):
        """Test RowParallelLinear forward pass."""
        in_features = 256
        out_features = 128
        batch_size = 4
        seq_len = 16

        # Create layer
        layer = RowParallelLinear(
            in_features=in_features,
            out_features=out_features,
            bias=True,
            input_is_parallel=False,  # Input is not partitioned
        )

        # Create input
        x = torch.randn(batch_size, seq_len, in_features)

        # Forward pass
        output = layer(x)

        # Check output shape
        assert output.shape == (batch_size, seq_len, out_features)

    def test_row_parallel_no_bias(self):
        """Test RowParallelLinear without bias."""
        layer = RowParallelLinear(
            in_features=256,
            out_features=128,
            bias=False,
        )

        assert layer.bias is None

        x = torch.randn(4, 16, 256)
        output = layer(x)

        assert output.shape == (4, 16, 128)

    def test_column_row_composition(self):
        """Test ColumnParallel -> RowParallel composition."""
        in_features = 128
        hidden_features = 512
        out_features = 128
        batch_size = 4
        seq_len = 16

        # Create two layers (like MLP up -> down)
        up_proj = ColumnParallelLinear(
            in_features=in_features,
            out_features=hidden_features,
            bias=True,
            gather_output=False,  # Keep sharded
        )

        down_proj = RowParallelLinear(
            in_features=hidden_features,
            out_features=out_features,
            bias=True,
            input_is_parallel=True,  # Input is already partitioned
        )

        # Forward pass
        x = torch.randn(batch_size, seq_len, in_features)
        hidden = up_proj(x)
        output = down_proj(hidden)

        # Check shapes
        assert hidden.shape == (batch_size, seq_len, hidden_features)
        assert output.shape == (batch_size, seq_len, out_features)

    def test_from_linear_column(self):
        """Test creating ColumnParallelLinear from nn.Linear."""
        in_features = 128
        out_features = 256

        # Create regular linear layer
        linear = nn.Linear(in_features, out_features)

        # Convert to parallel
        parallel = ColumnParallelLinear.from_linear(linear, gather_output=True)

        # Check parameters match
        assert torch.allclose(parallel.weight, linear.weight)
        assert torch.allclose(parallel.bias, linear.bias)

        # Check forward pass matches
        x = torch.randn(4, 16, in_features)
        output_linear = linear(x)
        output_parallel = parallel(x)

        assert torch.allclose(output_linear, output_parallel, atol=1e-5)

    def test_from_linear_row(self):
        """Test creating RowParallelLinear from nn.Linear."""
        in_features = 256
        out_features = 128

        # Create regular linear layer
        linear = nn.Linear(in_features, out_features)

        # Convert to parallel
        parallel = RowParallelLinear.from_linear(linear, input_is_parallel=False)

        # Check parameters match
        assert torch.allclose(parallel.weight, linear.weight)
        if linear.bias is not None:
            assert torch.allclose(parallel.bias, linear.bias)

        # Check forward pass matches
        x = torch.randn(4, 16, in_features)
        output_linear = linear(x)
        output_parallel = parallel(x)

        assert torch.allclose(output_linear, output_parallel, atol=1e-5)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="Requires at least 2 GPUs",
)
class TestParallelLayersMultiGPU:
    """Tests that require multiple GPUs (run with torchrun)."""

    def setup_method(self):
        """Setup before each test."""
        if "RANK" not in os.environ:
            pytest.skip("Not in distributed environment")

        init_distributed(backend="nccl")
        init_tensor_parallel()

    def teardown_method(self):
        """Cleanup after each test."""
        destroy_tensor_parallel()
        destroy_distributed()

    def test_column_parallel_sharding(self):
        """Test that ColumnParallel correctly shards output."""
        world_size = get_world_size()
        rank = get_rank()

        in_features = 128
        out_features = 256

        # Create layer
        layer = ColumnParallelLinear(
            in_features=in_features,
            out_features=out_features,
            bias=True,
        ).cuda()

        # Check weight shape (should be sharded)
        expected_out_features = out_features // world_size
        assert layer.weight.shape == (expected_out_features, in_features)
        assert layer.bias.shape == (expected_out_features,)

        # Forward pass
        x = torch.randn(4, 16, in_features, device="cuda")
        output = layer(x)

        # Output should be sharded
        assert output.shape == (4, 16, expected_out_features)

    def test_column_parallel_gather(self):
        """Test ColumnParallel with gather_output=True."""
        world_size = get_world_size()

        in_features = 128
        out_features = 256

        # Create layer with gather
        layer = ColumnParallelLinear(
            in_features=in_features,
            out_features=out_features,
            bias=True,
            gather_output=True,
        ).cuda()

        # Forward pass
        x = torch.randn(4, 16, in_features, device="cuda")
        output = layer(x)

        # Output should be full size (gathered)
        assert output.shape == (4, 16, out_features)

    def test_row_parallel_all_reduce(self):
        """Test that RowParallel performs all-reduce."""
        world_size = get_world_size()
        rank = get_rank()

        in_features = 256
        out_features = 128

        # Create layer
        layer = RowParallelLinear(
            in_features=in_features,
            out_features=out_features,
            bias=True,
            input_is_parallel=False,
        ).cuda()

        # Check weight shape (should be sharded)
        expected_in_features = in_features // world_size
        assert layer.weight.shape == (out_features, expected_in_features)

        # Bias only on rank 0
        if rank == 0:
            assert layer.bias is not None
            assert layer.bias.shape == (out_features,)
        else:
            assert layer.bias is None

        # Forward pass
        x = torch.randn(4, 16, in_features, device="cuda")
        output = layer(x)

        # Output should be full size (all-reduced)
        assert output.shape == (4, 16, out_features)

    def test_column_row_correctness(self):
        """Test that Column->Row gives correct result vs baseline."""
        world_size = get_world_size()

        in_features = 128
        hidden_features = 512
        out_features = 128

        # Create baseline (non-parallel) layers on rank 0
        if get_rank() == 0:
            linear1 = nn.Linear(in_features, hidden_features).cuda()
            linear2 = nn.Linear(hidden_features, out_features).cuda()
        else:
            linear1 = nn.Linear(in_features, hidden_features).cuda()
            linear2 = nn.Linear(hidden_features, out_features).cuda()

        # Broadcast weights to all ranks for fairness
        for param in linear1.parameters():
            torch.distributed.broadcast(param.data, src=0)
        for param in linear2.parameters():
            torch.distributed.broadcast(param.data, src=0)

        # Create parallel layers
        col_layer = ColumnParallelLinear.from_linear(linear1, gather_output=False).cuda()
        row_layer = RowParallelLinear.from_linear(linear2, input_is_parallel=True).cuda()

        # Forward pass
        x = torch.randn(4, 16, in_features, device="cuda")

        # Baseline
        h1 = linear1(x)
        y_baseline = linear2(h1)

        # Parallel
        h2 = col_layer(x)
        y_parallel = row_layer(h2)

        # Should match (within numerical error)
        assert torch.allclose(y_baseline, y_parallel, atol=1e-4)

    def test_invalid_feature_size(self):
        """Test that invalid feature sizes raise errors."""
        world_size = get_world_size()

        # out_features not divisible by world_size
        with pytest.raises(ValueError):
            ColumnParallelLinear(
                in_features=128,
                out_features=255,  # Not divisible by world_size
            )

        # in_features not divisible by world_size
        with pytest.raises(ValueError):
            RowParallelLinear(
                in_features=255,  # Not divisible by world_size
                out_features=128,
            )
