# SPDX-License-Identifier: Apache-2.0
"""
Process group management for distributed inference.

Handles initialization and management of PyTorch distributed process groups.
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import torch.distributed as dist


# Global state
_WORLD_SIZE: Optional[int] = None
_RANK: Optional[int] = None
_LOCAL_RANK: Optional[int] = None


def init_distributed(
    backend: str = "nccl",
    init_method: Optional[str] = None,
    world_size: Optional[int] = None,
    rank: Optional[int] = None,
    local_rank: Optional[int] = None,
) -> None:
    """
    Initialize distributed process group.

    Args:
        backend: Backend to use (nccl, gloo, mpi)
        init_method: Initialization method (env:// or tcp://...)
        world_size: Total number of processes
        rank: Rank of this process
        local_rank: Local rank on this node (for device assignment)
    """
    global _WORLD_SIZE, _RANK, _LOCAL_RANK

    if dist.is_initialized():
        return

    # Try to read from environment variables if not provided
    if world_size is None:
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if rank is None:
        rank = int(os.environ.get("RANK", "0"))
    if local_rank is None:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if init_method is None:
        init_method = os.environ.get("INIT_METHOD", "env://")

    # Explicit single-process mode is an override of launcher environment.
    # A stale RANK from torchrun must not leak into process-global state.
    if world_size == 1:
        rank = 0
        local_rank = 0

    # Store global state
    _WORLD_SIZE = world_size
    _RANK = rank
    _LOCAL_RANK = local_rank

    # Single process mode - no initialization needed
    if world_size == 1:
        return

    # Initialize process group
    dist.init_process_group(
        backend=backend,
        init_method=init_method,
        world_size=world_size,
        rank=rank,
    )

    # Set device for this process
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)


def destroy_distributed() -> None:
    """Destroy distributed process group."""
    global _WORLD_SIZE, _RANK, _LOCAL_RANK

    if dist.is_initialized():
        dist.destroy_process_group()

    _WORLD_SIZE = None
    _RANK = None
    _LOCAL_RANK = None


def is_distributed_initialized() -> bool:
    """Check if distributed is initialized."""
    return dist.is_available() and dist.is_initialized()


def get_world_size() -> int:
    """Get total number of processes."""
    if _WORLD_SIZE is not None:
        return _WORLD_SIZE
    if is_distributed_initialized():
        return dist.get_world_size()
    return 1


def get_rank() -> int:
    """Get rank of current process."""
    if _RANK is not None:
        return _RANK
    if is_distributed_initialized():
        return dist.get_rank()
    return 0


def get_local_rank() -> int:
    """Get local rank of current process (for device assignment)."""
    if _LOCAL_RANK is not None:
        return _LOCAL_RANK
    return 0
