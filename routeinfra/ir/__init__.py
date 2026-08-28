# SPDX-License-Identifier: Apache-2.0
"""RouteIR full-graph representation, passes, compiler, and lowerings."""

from .compiler import CompiledArtifact, RouteCompiler
from .executor import RouteIRExecutor
from .frontend import SUPPORTED_ARCHITECTURES, import_exported, import_fx
from .passes import MemoryAllocation, MemoryPlan, eliminate_dead_code, plan_memory
from .types import IRNode, IRRef, RouteGraph
from .kernels import KernelAutotuner, KernelRegistry, KernelTuningReceipt, builtin_kernel_registry
from .parity import RouteIRParityReport, check_routeir_parity

__all__ = [
    "CompiledArtifact",
    "IRNode",
    "IRRef",
    "MemoryAllocation",
    "MemoryPlan",
    "RouteCompiler",
    "RouteGraph",
    "RouteIRExecutor",
    "SUPPORTED_ARCHITECTURES",
    "eliminate_dead_code",
    "import_exported",
    "import_fx",
    "plan_memory",
    "KernelAutotuner",
    "KernelRegistry",
    "KernelTuningReceipt",
    "builtin_kernel_registry",
    "RouteIRParityReport",
    "check_routeir_parity",
]
