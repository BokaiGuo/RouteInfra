# SPDX-License-Identifier: Apache-2.0
"""
Communication primitives for distributed inference.

Provides wrappers around PyTorch distributed communication operations.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.distributed as dist

from routeinfra.native.distributed.process_group import is_distributed_initialized


def all_reduce(
    tensor: torch.Tensor,
    op: dist.ReduceOp = dist.ReduceOp.SUM,
    group: Optional[dist.ProcessGroup] = None,
    async_op: bool = False,
) -> Optional[dist.Work]:
    """
    All-reduce a tensor across the process group.

    Args:
        tensor: Tensor to reduce (modified in-place)
        op: Reduction operation (SUM, PRODUCT, MIN, MAX, etc.)
        group: Process group (default: world)
        async_op: If True, returns a Work handle for async operation

    Returns:
        Work handle if async_op=True, else None
    """
    if not is_distributed_initialized():
        return None

    return dist.all_reduce(tensor, op=op, group=group, async_op=async_op)


def all_gather(
    tensor: torch.Tensor,
    group: Optional[dist.ProcessGroup] = None,
    async_op: bool = False,
) -> tuple[list[torch.Tensor], Optional[dist.Work]]:
    """
    All-gather tensors across the process group.

    Args:
        tensor: Tensor to gather
        group: Process group (default: world)
        async_op: If True, returns a Work handle for async operation

    Returns:
        Tuple of (tensor_list, work_handle)
        - tensor_list: List of gathered tensors from all ranks
        - work_handle: Work handle if async_op=True, else None
    """
    if not is_distributed_initialized():
        return [tensor], None

    # Determine world size
    if group is not None:
        world_size = dist.get_world_size(group)
    else:
        world_size = dist.get_world_size()

    # Create output tensor list
    tensor_list = [torch.empty_like(tensor) for _ in range(world_size)]

    # Perform all-gather
    work = dist.all_gather(tensor_list, tensor, group=group, async_op=async_op)

    return tensor_list, work


def broadcast(
    tensor: torch.Tensor,
    src: int = 0,
    group: Optional[dist.ProcessGroup] = None,
    async_op: bool = False,
) -> Optional[dist.Work]:
    """
    Broadcast a tensor from source rank to all ranks.

    Args:
        tensor: Tensor to broadcast (modified in-place on non-src ranks)
        src: Source rank
        group: Process group (default: world)
        async_op: If True, returns a Work handle for async operation

    Returns:
        Work handle if async_op=True, else None
    """
    if not is_distributed_initialized():
        return None

    return dist.broadcast(tensor, src=src, group=group, async_op=async_op)


def barrier(group: Optional[dist.ProcessGroup] = None) -> None:
    """
    Synchronize all processes in the group.

    Args:
        group: Process group (default: world)
    """
    if not is_distributed_initialized():
        return

    dist.barrier(group=group)


def reduce_scatter(
    output: torch.Tensor,
    input_list: list[torch.Tensor],
    op: dist.ReduceOp = dist.ReduceOp.SUM,
    group: Optional[dist.ProcessGroup] = None,
    async_op: bool = False,
) -> Optional[dist.Work]:
    """
    Reduce-scatter operation: reduce tensors then scatter to ranks.

    Args:
        output: Output tensor (receives scattered result)
        input_list: List of tensors to reduce
        op: Reduction operation
        group: Process group (default: world)
        async_op: If True, returns a Work handle for async operation

    Returns:
        Work handle if async_op=True, else None
    """
    if not is_distributed_initialized():
        # In single-process mode, just copy first tensor
        if input_list:
            output.copy_(input_list[0])
        return None

    return dist.reduce_scatter(
        output,
        input_list,
        op=op,
        group=group,
        async_op=async_op,
    )


def all_to_all(
    output_tensor_list: list[torch.Tensor],
    input_tensor_list: list[torch.Tensor],
    group: Optional[dist.ProcessGroup] = None,
    async_op: bool = False,
) -> Optional[dist.Work]:
    """
    All-to-all communication: each rank sends different data to each rank.

    Args:
        output_tensor_list: Output tensor list (receives data)
        input_tensor_list: Input tensor list (data to send)
        group: Process group (default: world)
        async_op: If True, returns a Work handle for async operation

    Returns:
        Work handle if async_op=True, else None
    """
    if not is_distributed_initialized():
        # In single-process mode, just copy
        for out, inp in zip(output_tensor_list, input_tensor_list):
            out.copy_(inp)
        return None

    return dist.all_to_all(
        output_tensor_list,
        input_tensor_list,
        group=group,
        async_op=async_op,
    )
