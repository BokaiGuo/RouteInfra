# SPDX-License-Identifier: Apache-2.0
"""计算图优化模块。

支持：torch.compile, AMP, compile_mode (reduce-overhead 等)。
可选后端：onnxruntime, openvino, tvm。
"""

from .graph import (
    apply_graph_optimizations,
    optimize_model,
    resolve_attn_implementation,
    get_amp_context,
)
from .graph import GraphOptimizationConfig

__all__ = [
    "apply_graph_optimizations",
    "optimize_model",
    "resolve_attn_implementation",
    "get_amp_context",
    "GraphOptimizationConfig",
]
