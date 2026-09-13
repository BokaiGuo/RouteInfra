# SPDX-License-Identifier: Apache-2.0
"""
Parallel linear layers for Tensor Parallelism.

Provides ColumnParallelLinear and RowParallelLinear for efficient multi-GPU inference.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from routeinfra.native.distributed.communication import all_reduce, all_gather
from routeinfra.native.distributed.tensor_parallel import (
    get_tensor_parallel_group,
    get_tensor_parallel_rank,
    get_tensor_parallel_world_size,
    split_tensor_along_dim,
)


class ColumnParallelLinear(nn.Module):
    """
    Column-parallel linear layer.

    The weight matrix is split along the output dimension (columns).
    Each GPU holds a portion of the columns.

    Input: [batch, seq_len, in_features]
    Weight (per GPU): [in_features, out_features // tp_world_size]
    Output: [batch, seq_len, out_features // tp_world_size]

    No communication on forward pass. Output remains sharded unless
    gather_output=True.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        gather_output: bool = False,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
    ):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.gather_output = gather_output

        # Get TP info
        self.tp_world_size = get_tensor_parallel_world_size()
        self.tp_rank = get_tensor_parallel_rank()

        # Output features per GPU
        if out_features % self.tp_world_size != 0:
            raise ValueError(
                f"out_features ({out_features}) must be divisible by "
                f"tp_world_size ({self.tp_world_size})"
            )
        self.out_features_per_partition = out_features // self.tp_world_size

        # Create weight and bias
        self.weight = nn.Parameter(
            torch.empty(
                self.out_features_per_partition,
                in_features,
                dtype=dtype,
                device=device,
            )
        )

        if bias:
            self.bias = nn.Parameter(
                torch.empty(
                    self.out_features_per_partition,
                    dtype=dtype,
                    device=device,
                )
            )
        else:
            self.register_parameter("bias", None)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights using standard initialization."""
        # Use Kaiming uniform initialization
        nn.init.kaiming_uniform_(self.weight, a=torch.nn.init.calculate_gain("linear"))
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            input: Input tensor [batch, seq_len, in_features]

        Returns:
            Output tensor [batch, seq_len, out_features] if gather_output=True
            else [batch, seq_len, out_features_per_partition]
        """
        # Linear transformation
        output = F.linear(input, self.weight, self.bias)

        # Gather output if requested
        if self.gather_output and self.tp_world_size > 1:
            # All-gather along the last dimension
            tensor_list, _ = all_gather(
                output,
                group=get_tensor_parallel_group(),
            )
            output = torch.cat(tensor_list, dim=-1)

        return output

    @staticmethod
    def from_linear(
        linear: nn.Linear,
        gather_output: bool = False,
    ) -> ColumnParallelLinear:
        """
        Create ColumnParallelLinear from a regular Linear layer.

        Args:
            linear: Source linear layer
            gather_output: Whether to gather output

        Returns:
            ColumnParallelLinear with sharded weights
        """
        tp_world_size = get_tensor_parallel_world_size()
        tp_rank = get_tensor_parallel_rank()

        # Create column parallel layer
        layer = ColumnParallelLinear(
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=linear.bias is not None,
            gather_output=gather_output,
            dtype=linear.weight.dtype,
            device=linear.weight.device,
        )

        # Shard weight along output dimension (dim 0)
        with torch.no_grad():
            weight_shard = split_tensor_along_dim(
                linear.weight,
                dim=0,
                num_partitions=tp_world_size,
            )
            layer.weight.copy_(weight_shard)

            # Shard bias if present
            if linear.bias is not None:
                bias_shard = split_tensor_along_dim(
                    linear.bias,
                    dim=0,
                    num_partitions=tp_world_size,
                )
                layer.bias.copy_(bias_shard)

        return layer


class RowParallelLinear(nn.Module):
    """
    Row-parallel linear layer.

    The weight matrix is split along the input dimension (rows).
    Each GPU holds a portion of the rows.

    Input: [batch, seq_len, in_features // tp_world_size]
    Weight (per GPU): [out_features, in_features // tp_world_size]
    Output: [batch, seq_len, out_features]

    All-reduce on forward pass to sum partial results across GPUs.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        input_is_parallel: bool = True,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
    ):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.input_is_parallel = input_is_parallel

        # Get TP info
        self.tp_world_size = get_tensor_parallel_world_size()
        self.tp_rank = get_tensor_parallel_rank()

        # Input features per GPU
        if in_features % self.tp_world_size != 0:
            raise ValueError(
                f"in_features ({in_features}) must be divisible by "
                f"tp_world_size ({self.tp_world_size})"
            )
        self.in_features_per_partition = in_features // self.tp_world_size

        # Create weight and bias
        self.weight = nn.Parameter(
            torch.empty(
                out_features,
                self.in_features_per_partition,
                dtype=dtype,
                device=device,
            )
        )

        if bias:
            # Bias is not partitioned - only rank 0 holds it
            if self.tp_rank == 0:
                self.bias = nn.Parameter(
                    torch.empty(
                        out_features,
                        dtype=dtype,
                        device=device,
                    )
                )
            else:
                self.register_parameter("bias", None)
        else:
            self.register_parameter("bias", None)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights using standard initialization."""
        # Use Kaiming uniform initialization
        nn.init.kaiming_uniform_(self.weight, a=torch.nn.init.calculate_gain("linear"))
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            input: Input tensor [batch, seq_len, in_features // tp_world_size]
                   if input_is_parallel=True, else [batch, seq_len, in_features]

        Returns:
            Output tensor [batch, seq_len, out_features]
        """
        # If input is not parallel, split it first
        if not self.input_is_parallel and self.tp_world_size > 1:
            input = split_tensor_along_dim(
                input,
                dim=-1,
                num_partitions=self.tp_world_size,
            )

        # Linear transformation (produces partial result)
        output = F.linear(input, self.weight)

        # All-reduce to sum partial results
        if self.tp_world_size > 1:
            all_reduce(
                output,
                group=get_tensor_parallel_group(),
            )

        # Add bias (only on rank 0)
        if self.bias is not None:
            output = output + self.bias

        return output

    @staticmethod
    def from_linear(
        linear: nn.Linear,
        input_is_parallel: bool = True,
    ) -> RowParallelLinear:
        """
        Create RowParallelLinear from a regular Linear layer.

        Args:
            linear: Source linear layer
            input_is_parallel: Whether input is already partitioned

        Returns:
            RowParallelLinear with sharded weights
        """
        tp_world_size = get_tensor_parallel_world_size()
        tp_rank = get_tensor_parallel_rank()

        # Create row parallel layer
        layer = RowParallelLinear(
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=linear.bias is not None,
            input_is_parallel=input_is_parallel,
            dtype=linear.weight.dtype,
            device=linear.weight.device,
        )

        # Shard weight along input dimension (dim 1)
        with torch.no_grad():
            weight_shard = split_tensor_along_dim(
                linear.weight,
                dim=1,
                num_partitions=tp_world_size,
            )
            layer.weight.copy_(weight_shard)

            # Bias only on rank 0
            if linear.bias is not None and tp_rank == 0:
                layer.bias.copy_(linear.bias)

        return layer
