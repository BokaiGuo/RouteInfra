# SPDX-License-Identifier: Apache-2.0
"""
异构计算模块 - CPU/GPU 重叠、流水线、预取。

实现 CPU tokenization 与 GPU 计算的流水线重叠，充分利用异构硬件。
"""

from .config import HeterogeneousConfig, get_default_heterogeneous_config
from .pipeline import create_heterogeneous_prefetch_iterator
from .runtime import apply_heterogeneous_runtime_tuning

__all__ = [
    "HeterogeneousConfig",
    "get_default_heterogeneous_config",
    "create_heterogeneous_prefetch_iterator",
    "apply_heterogeneous_runtime_tuning",
]
