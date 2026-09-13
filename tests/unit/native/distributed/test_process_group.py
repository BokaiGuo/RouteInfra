# SPDX-License-Identifier: Apache-2.0
"""
Unit tests for process group management.
"""

import os
import pytest
import torch
import torch.distributed as dist

from routeinfra.native.distributed.process_group import (
    init_distributed,
    destroy_distributed,
    is_distributed_initialized,
    get_world_size,
    get_rank,
    get_local_rank,
)


class TestProcessGroup:
    """Test process group initialization and management."""

    def test_single_process_mode(self):
        """Test that single process mode works without actual distributed init."""
        # Clean state
        if dist.is_initialized():
            dist.destroy_process_group()

        # Initialize with world_size=1
        init_distributed(world_size=1, rank=0, local_rank=0)

        # Should not actually initialize distributed
        assert not dist.is_initialized()
        assert get_world_size() == 1
        assert get_rank() == 0
        assert get_local_rank() == 0

        # Cleanup
        destroy_distributed()

    def test_environment_variable_reading(self, monkeypatch):
        """Test reading configuration from environment variables."""
        if dist.is_initialized():
            dist.destroy_process_group()

        # Set environment variables
        monkeypatch.setenv("WORLD_SIZE", "4")
        monkeypatch.setenv("RANK", "2")
        monkeypatch.setenv("LOCAL_RANK", "2")

        # Initialize (will be single process since we can't actually spawn)
        init_distributed(world_size=1)

        # Should read from env but use override
        assert get_world_size() == 1
        assert get_rank() == 0

        destroy_distributed()

    def test_get_functions_before_init(self):
        """Test that get functions return sensible defaults before init."""
        if dist.is_initialized():
            dist.destroy_process_group()

        # Should return defaults
        assert get_world_size() == 1
        assert get_rank() == 0
        assert get_local_rank() == 0

    def test_double_init_is_safe(self):
        """Test that calling init twice is safe (idempotent)."""
        if dist.is_initialized():
            dist.destroy_process_group()

        init_distributed(world_size=1)
        init_distributed(world_size=1)  # Should not error

        assert get_world_size() == 1

        destroy_distributed()

    def test_destroy_without_init(self):
        """Test that destroy without init is safe."""
        if dist.is_initialized():
            dist.destroy_process_group()

        # Should not error
        destroy_distributed()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="Requires at least 2 GPUs",
)
class TestMultiGPU:
    """Tests that require multiple GPUs (usually run with torchrun)."""

    def test_multi_gpu_init(self):
        """Test multi-GPU initialization."""
        # This test should be run with torchrun -nproc_per_node=2
        # Skip if not in distributed environment
        if "RANK" not in os.environ:
            pytest.skip("Not in distributed environment")

        init_distributed(backend="nccl")

        world_size = get_world_size()
        rank = get_rank()

        # Should have actual distributed setup
        assert world_size > 1
        assert 0 <= rank < world_size
        assert is_distributed_initialized()

        # Device should be set
        assert torch.cuda.current_device() == get_local_rank()

        destroy_distributed()
