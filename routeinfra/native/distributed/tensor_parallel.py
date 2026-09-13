# SPDX-License-Identifier: Apache-2.0
"""
Tensor Parallelism utilities.

Manages tensor parallel process groups and provides TP-specific utilities.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.distributed as dist

from routeinfra.native.distributed.process_group import (
    get_world_size,
    get_rank,
    is_distributed_initialized,
)


# Global tensor parallel state
_TP_GROUP: Optional[dist.ProcessGroup] = None
_TP_WORLD_SIZE: int = 1
_TP_RANK: int = 0


def init_tensor_parallel(tp_size: Optional[int] = None) -> None:
    """
    Initialize tensor parallel process group.

    Args:
        tp_size: Tensor parallel size. If None, uses full world size.
    """
    global _TP_GROUP, _TP_WORLD_SIZE, _TP_RANK

    world_size = get_world_size()
    rank = get_rank()

    if tp_size is None:
        tp_size = world_size

    if tp_size == 1:
        _TP_WORLD_SIZE = 1
        _TP_RANK = 0
        _TP_GROUP = None
        return

    if tp_size > world_size:
        raise ValueError(
            f"Tensor parallel size ({tp_size}) cannot be larger than world size ({world_size})"
        )

    if world_size % tp_size != 0:
        raise ValueError(
            f"World size ({world_size}) must be divisible by tensor parallel size ({tp_size})"
        )

    # Create tensor parallel groups
    # For simplicity, we assume a single TP group across all ranks
    # More complex setups (TP + PP + DP) would need multiple groups
    if is_distributed_initialized():
        for i in range(world_size // tp_size):
            ranks = list(range(i * tp_size, (i + 1) * tp_size))
            group = dist.new_group(ranks)
            if rank in ranks:
                _TP_GROUP = group
                _TP_RANK = ranks.index(rank)
                _TP_WORLD_SIZE = tp_size
    else:
        _TP_WORLD_SIZE = 1
        _TP_RANK = 0
        _TP_GROUP = None


def destroy_tensor_parallel() -> None:
    """Destroy tensor parallel process group."""
    global _TP_GROUP, _TP_WORLD_SIZE, _TP_RANK

    _TP_GROUP = None
    _TP_WORLD_SIZE = 1
    _TP_RANK = 0


def get_tensor_parallel_group() -> Optional[dist.ProcessGroup]:
    """Get tensor parallel process group."""
    return _TP_GROUP


def get_tensor_parallel_rank() -> int:
    """Get rank within tensor parallel group."""
    return _TP_RANK


def get_tensor_parallel_world_size() -> int:
    """Get tensor parallel world size."""
    return _TP_WORLD_SIZE


def get_tensor_parallel_src_rank() -> int:
    """
    Get the global rank of the source rank (rank 0) in TP group.

    Used for operations like broadcast where we need the global rank.
    """
    if _TP_GROUP is None:
        return 0

    # For simplicity, assume TP group is contiguous ranks
    # In more complex setups, would need to track this explicitly
    return (get_rank() // _TP_WORLD_SIZE) * _TP_WORLD_SIZE


def split_tensor_along_dim(
    tensor: torch.Tensor,
    dim: int,
    num_partitions: Optional[int] = None,
) -> torch.Tensor:
    """
    Split tensor along a dimension for tensor parallelism.

    Args:
        tensor: Tensor to split
        dim: Dimension to split along
        num_partitions: Number of partitions (default: TP world size)

    Returns:
        Tensor partition for current TP rank
    """
    if num_partitions is None:
        num_partitions = get_tensor_parallel_world_size()

    if num_partitions == 1:
        return tensor

    # Get partition size
    size = tensor.size(dim)
    if size % num_partitions != 0:
        raise ValueError(
            f"Tensor size {size} along dimension {dim} must be divisible by {num_partitions}"
        )

    partition_size = size // num_partitions
    rank = get_tensor_parallel_rank()

    # Slice tensor
    start_idx = rank * partition_size
    end_idx = (rank + 1) * partition_size

    indices = [slice(None)] * tensor.ndim
    indices[dim] = slice(start_idx, end_idx)

    return tensor[tuple(indices)].contiguous()


def gather_tensor_along_dim(
    tensor: torch.Tensor,
    dim: int,
    num_partitions: Optional[int] = None,
) -> torch.Tensor:
    """
    Gather tensor partitions along a dimension.

    Args:
        tensor: Tensor partition
        dim: Dimension to gather along
        num_partitions: Number of partitions (default: TP world size)

    Returns:
        Gathered full tensor
    """
    if num_partitions is None:
        num_partitions = get_tensor_parallel_world_size()

    if num_partitions == 1:
        return tensor

    # Create list to hold gathered tensors
    tensor_list = [torch.empty_like(tensor) for _ in range(num_partitions)]

    # All-gather
    if is_distributed_initialized() and _TP_GROUP is not None:
        dist.all_gather(tensor_list, tensor, group=_TP_GROUP)
    else:
        tensor_list = [tensor]

    # Concatenate along dimension
    return torch.cat(tensor_list, dim=dim)
