# SPDX-License-Identifier: Apache-2.0
"""
Distributed training and inference primitives.

Provides Tensor Parallelism support for multi-GPU inference.
"""

from routeinfra.native.distributed.process_group import (
    init_distributed,
    destroy_distributed,
    is_distributed_initialized,
    get_world_size,
    get_rank,
)

from routeinfra.native.distributed.tensor_parallel import (
    init_tensor_parallel,
    destroy_tensor_parallel,
    get_tensor_parallel_group,
    get_tensor_parallel_rank,
    get_tensor_parallel_world_size,
    get_tensor_parallel_src_rank,
)

from routeinfra.native.distributed.communication import (
    all_reduce,
    all_gather,
    broadcast,
    barrier,
)

from routeinfra.native.distributed.parallel_layers import (
    ColumnParallelLinear,
    RowParallelLinear,
)


__all__ = [
    # Process group management
    "init_distributed",
    "destroy_distributed",
    "is_distributed_initialized",
    "get_world_size",
    "get_rank",
    # Tensor Parallelism
    "init_tensor_parallel",
    "destroy_tensor_parallel",
    "get_tensor_parallel_group",
    "get_tensor_parallel_rank",
    "get_tensor_parallel_world_size",
    "get_tensor_parallel_src_rank",
    # Communication primitives
    "all_reduce",
    "all_gather",
    "broadcast",
    "barrier",
    # Parallel layers
    "ColumnParallelLinear",
    "RowParallelLinear",
]
