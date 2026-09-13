# SPDX-License-Identifier: Apache-2.0
"""
Unit tests for Tensor Parallelism utilities.
"""

import os
import pytest
import torch
import torch.distributed as dist

from routeinfra.native.distributed.process_group import (
    init_distributed,
    destroy_distributed,
    get_rank,
    get_world_size,
)
from routeinfra.native.distributed.tensor_parallel import (
    init_tensor_parallel,
    destroy_tensor_parallel,
    get_tensor_parallel_group,
    get_tensor_parallel_rank,
    get_tensor_parallel_world_size,
    get_tensor_parallel_src_rank,
    split_tensor_along_dim,
    gather_tensor_along_dim,
)


class TestTensorParallelSingleGPU:
    """Test tensor parallel utilities in single-GPU mode."""

    def setup_method(self):
        """Setup before each test."""
        if dist.is_initialized():
            dist.destroy_process_group()
        init_distributed(world_size=1, rank=0)
        init_tensor_parallel(tp_size=1)

    def teardown_method(self):
        """Cleanup after each test."""
        destroy_tensor_parallel()
        destroy_distributed()

    def test_tp_group_single_gpu(self):
        """Test TP group in single GPU mode."""
        assert get_tensor_parallel_world_size() == 1
        assert get_tensor_parallel_rank() == 0
        assert get_tensor_parallel_group() is None
        assert get_tensor_parallel_src_rank() == 0

    def test_split_tensor_single_gpu(self):
        """Test split_tensor in single GPU mode (should be no-op)."""
        tensor = torch.randn(4, 8, 128)

        split = split_tensor_along_dim(tensor, dim=2, num_partitions=1)

        # Should be unchanged
        assert split.shape == tensor.shape
        assert torch.allclose(split, tensor)

    def test_gather_tensor_single_gpu(self):
        """Test gather_tensor in single GPU mode (should be no-op)."""
        tensor = torch.randn(4, 8, 128)

        gathered = gather_tensor_along_dim(tensor, dim=2, num_partitions=1)

        # Should be unchanged
        assert gathered.shape == tensor.shape
        assert torch.allclose(gathered, tensor)

    def test_split_and_gather_roundtrip(self):
        """Test that split -> gather is identity."""
        tensor = torch.randn(4, 8, 128)

        split = split_tensor_along_dim(tensor, dim=2, num_partitions=1)
        gathered = gather_tensor_along_dim(split, dim=2, num_partitions=1)

        assert torch.allclose(gathered, tensor)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="Requires at least 2 GPUs",
)
class TestTensorParallelMultiGPU:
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

    def test_tp_group_creation(self):
        """Test TP group is created correctly."""
        world_size = get_world_size()
        rank = get_rank()

        tp_world_size = get_tensor_parallel_world_size()
        tp_rank = get_tensor_parallel_rank()

        # TP world size should match world size (simple case)
        assert tp_world_size == world_size

        # TP rank should match rank
        assert tp_rank == rank

        # Group should exist
        assert get_tensor_parallel_group() is not None

    def test_split_tensor_along_last_dim(self):
        """Test splitting tensor along last dimension."""
        world_size = get_world_size()
        rank = get_rank()

        # Create tensor divisible by world_size
        tensor = torch.arange(0, 128, device="cuda").view(1, 1, 128).float()

        # Broadcast to all ranks
        dist.broadcast(tensor, src=0)

        # Split
        split = split_tensor_along_dim(tensor, dim=2, num_partitions=world_size)

        # Check shape
        expected_size = 128 // world_size
        assert split.shape == (1, 1, expected_size)

        # Check values (each rank should have different partition)
        start_idx = rank * expected_size
        end_idx = (rank + 1) * expected_size
        expected = torch.arange(start_idx, end_idx, device="cuda").float()

        assert torch.allclose(split.squeeze(), expected)

    def test_split_tensor_along_first_dim(self):
        """Test splitting tensor along first dimension."""
        world_size = get_world_size()
        rank = get_rank()

        # Create tensor
        size = 128
        tensor = torch.arange(0, size, device="cuda").view(size, 1, 1).float()

        # Broadcast to all ranks
        dist.broadcast(tensor, src=0)

        # Split along dim 0
        split = split_tensor_along_dim(tensor, dim=0, num_partitions=world_size)

        # Check shape
        expected_size = size // world_size
        assert split.shape == (expected_size, 1, 1)

        # Check values
        start_idx = rank * expected_size
        end_idx = (rank + 1) * expected_size
        expected = torch.arange(start_idx, end_idx, device="cuda").float()

        assert torch.allclose(split.squeeze(), expected)

    def test_gather_tensor(self):
        """Test gathering tensor partitions."""
        world_size = get_world_size()
        rank = get_rank()

        # Each rank creates its partition
        partition_size = 32
        partition = torch.ones(1, 1, partition_size, device="cuda") * rank

        # Gather
        gathered = gather_tensor_along_dim(partition, dim=2, num_partitions=world_size)

        # Check shape
        expected_size = partition_size * world_size
        assert gathered.shape == (1, 1, expected_size)

        # Check values (should be [0, 0, ..., 1, 1, ..., 2, 2, ..., etc])
        for i in range(world_size):
            start = i * partition_size
            end = (i + 1) * partition_size
            expected_val = float(i)
            assert torch.allclose(
                gathered[0, 0, start:end],
                torch.ones(partition_size, device="cuda") * expected_val,
            )

    def test_split_gather_roundtrip(self):
        """Test that split -> gather recovers original tensor."""
        world_size = get_world_size()

        # Create original tensor on rank 0
        original = torch.randn(4, 8, 128, device="cuda")

        # Broadcast to all ranks
        dist.broadcast(original, src=0)

        # Split
        split = split_tensor_along_dim(original, dim=2, num_partitions=world_size)

        # Gather
        gathered = gather_tensor_along_dim(split, dim=2, num_partitions=world_size)

        # Should match original
        assert gathered.shape == original.shape
        assert torch.allclose(gathered, original, atol=1e-6)

    def test_invalid_partition_size(self):
        """Test that invalid partition sizes raise errors."""
        world_size = get_world_size()

        # Size not divisible by world_size
        tensor = torch.randn(1, 1, 127, device="cuda")  # 127 not divisible by 2+

        if world_size > 1:
            with pytest.raises(ValueError):
                split_tensor_along_dim(tensor, dim=2, num_partitions=world_size)

    def test_custom_tp_size(self):
        """Test creating TP group with custom size."""
        world_size = get_world_size()

        if world_size < 4:
            pytest.skip("Requires at least 4 GPUs for this test")

        # Reinitialize with TP size = 2
        destroy_tensor_parallel()
        init_tensor_parallel(tp_size=2)

        tp_world_size = get_tensor_parallel_world_size()
        tp_rank = get_tensor_parallel_rank()

        assert tp_world_size == 2
        assert 0 <= tp_rank < 2

        # Test split with TP size
        tensor = torch.randn(1, 1, 128, device="cuda")
        dist.broadcast(tensor, src=0)

        split = split_tensor_along_dim(tensor, dim=2, num_partitions=2)
        assert split.shape == (1, 1, 64)

    def test_tp_size_larger_than_world(self):
        """Test that TP size larger than world size raises error."""
        world_size = get_world_size()

        destroy_tensor_parallel()

        with pytest.raises(ValueError, match="cannot be larger than world size"):
            init_tensor_parallel(tp_size=world_size + 1)

    def test_tp_size_not_divisible(self):
        """Test that TP size not dividing world size raises error."""
        world_size = get_world_size()

        if world_size < 4:
            pytest.skip("Requires at least 4 GPUs")

        destroy_tensor_parallel()

        # Try to create TP group of size 3 when world_size=4
        if world_size == 4:
            with pytest.raises(ValueError, match="must be divisible"):
                init_tensor_parallel(tp_size=3)
