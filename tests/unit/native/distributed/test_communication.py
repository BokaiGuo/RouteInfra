# SPDX-License-Identifier: Apache-2.0
"""
Unit tests for communication primitives.
"""

import os
import pytest
import torch
import torch.distributed as dist

from routeinfra.native.distributed.process_group import (
    init_distributed,
    destroy_distributed,
    get_world_size,
    get_rank,
)
from routeinfra.native.distributed.communication import (
    all_reduce,
    all_gather,
    broadcast,
    barrier,
)


class TestCommunicationSingleGPU:
    """Test communication primitives in single-GPU mode."""

    def setup_method(self):
        """Setup before each test."""
        if dist.is_initialized():
            dist.destroy_process_group()
        init_distributed(world_size=1, rank=0)

    def teardown_method(self):
        """Cleanup after each test."""
        destroy_distributed()

    def test_all_reduce_single_gpu(self):
        """Test all_reduce in single GPU mode (should be no-op)."""
        tensor = torch.tensor([1.0, 2.0, 3.0])
        original = tensor.clone()

        all_reduce(tensor)

        # Should be unchanged in single GPU mode
        assert torch.allclose(tensor, original)

    def test_all_gather_single_gpu(self):
        """Test all_gather in single GPU mode."""
        tensor = torch.tensor([1.0, 2.0, 3.0])

        tensor_list, _ = all_gather(tensor)

        # Should return list with single tensor
        assert len(tensor_list) == 1
        assert torch.allclose(tensor_list[0], tensor)

    def test_broadcast_single_gpu(self):
        """Test broadcast in single GPU mode (should be no-op)."""
        tensor = torch.tensor([1.0, 2.0, 3.0])
        original = tensor.clone()

        broadcast(tensor, src=0)

        # Should be unchanged
        assert torch.allclose(tensor, original)

    def test_barrier_single_gpu(self):
        """Test barrier in single GPU mode (should be no-op)."""
        # Should not hang or error
        barrier()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="Requires at least 2 GPUs",
)
class TestCommunicationMultiGPU:
    """Tests that require multiple GPUs (run with torchrun)."""

    def setup_method(self):
        """Setup before each test."""
        if "RANK" not in os.environ:
            pytest.skip("Not in distributed environment")

        init_distributed(backend="nccl")

    def teardown_method(self):
        """Cleanup after each test."""
        destroy_distributed()

    def test_all_reduce_sum(self):
        """Test all_reduce with SUM operation."""
        rank = get_rank()
        world_size = get_world_size()

        # Each rank contributes its rank value
        tensor = torch.tensor([float(rank)], device="cuda")

        all_reduce(tensor, op=dist.ReduceOp.SUM)

        # Expected: sum of all ranks = 0 + 1 + ... + (world_size - 1)
        expected = sum(range(world_size))
        assert torch.allclose(tensor, torch.tensor([float(expected)], device="cuda"))

    def test_all_reduce_max(self):
        """Test all_reduce with MAX operation."""
        rank = get_rank()
        world_size = get_world_size()

        tensor = torch.tensor([float(rank)], device="cuda")

        all_reduce(tensor, op=dist.ReduceOp.MAX)

        # Expected: max rank = world_size - 1
        expected = world_size - 1
        assert torch.allclose(tensor, torch.tensor([float(expected)], device="cuda"))

    def test_all_gather(self):
        """Test all_gather operation."""
        rank = get_rank()
        world_size = get_world_size()

        # Each rank has its rank value
        tensor = torch.tensor([float(rank)], device="cuda")

        tensor_list, _ = all_gather(tensor)

        # Should receive tensors from all ranks
        assert len(tensor_list) == world_size
        for i, t in enumerate(tensor_list):
            assert torch.allclose(t, torch.tensor([float(i)], device="cuda"))

    def test_broadcast(self):
        """Test broadcast operation."""
        rank = get_rank()

        # Rank 0 has value 42, others have 0
        if rank == 0:
            tensor = torch.tensor([42.0], device="cuda")
        else:
            tensor = torch.tensor([0.0], device="cuda")

        broadcast(tensor, src=0)

        # All ranks should now have 42
        assert torch.allclose(tensor, torch.tensor([42.0], device="cuda"))

    def test_barrier(self):
        """Test barrier synchronization."""
        # All ranks should wait at barrier
        barrier()

        # If we reach here, barrier worked
        assert True

    def test_all_reduce_with_large_tensor(self):
        """Test all_reduce with larger tensor."""
        rank = get_rank()
        world_size = get_world_size()

        # Create larger tensor
        tensor = torch.ones(1000, device="cuda") * rank

        all_reduce(tensor, op=dist.ReduceOp.SUM)

        # Expected: sum of all ranks for each element
        expected = sum(range(world_size))
        assert torch.allclose(tensor, torch.ones(1000, device="cuda") * expected)


class TestCommunicationAsync:
    """Test async communication operations."""

    def setup_method(self):
        """Setup before each test."""
        if "RANK" not in os.environ:
            pytest.skip("Not in distributed environment")

        if not torch.cuda.is_available():
            pytest.skip("Requires CUDA")

        init_distributed(backend="nccl")

    def teardown_method(self):
        """Cleanup after each test."""
        destroy_distributed()

    @pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.device_count() < 2,
        reason="Requires at least 2 GPUs",
    )
    def test_async_all_reduce(self):
        """Test async all_reduce."""
        rank = get_rank()
        world_size = get_world_size()

        tensor = torch.tensor([float(rank)], device="cuda")

        # Launch async operation
        work = all_reduce(tensor, async_op=True)

        # Do some computation while communication happens
        dummy = torch.ones(100, device="cuda") * 2

        # Wait for completion
        if work is not None:
            work.wait()

        # Check result
        expected = sum(range(world_size))
        assert torch.allclose(tensor, torch.tensor([float(expected)], device="cuda"))

    @pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.device_count() < 2,
        reason="Requires at least 2 GPUs",
    )
    def test_async_all_gather(self):
        """Test async all_gather."""
        rank = get_rank()
        world_size = get_world_size()

        tensor = torch.tensor([float(rank)], device="cuda")

        # Launch async operation
        tensor_list, work = all_gather(tensor, async_op=True)

        # Do some computation
        dummy = torch.ones(100, device="cuda") * 2

        # Wait for completion
        if work is not None:
            work.wait()

        # Check result
        assert len(tensor_list) == world_size
        for i, t in enumerate(tensor_list):
            assert torch.allclose(t, torch.tensor([float(i)], device="cuda"))
