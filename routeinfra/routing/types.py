# SPDX-License-Identifier: Apache-2.0
"""Typed facts and results shared by RouteInfra discovery and routing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional, Tuple


@dataclass
class DeviceInfo:
    """The execution device RouteInfra is allowed to use."""

    kind: str
    name: str
    index: Optional[int] = None
    total_memory_bytes: Optional[int] = None
    free_memory_bytes: Optional[int] = None
    compute_capability: Optional[str] = None
    supports_bfloat16: bool = False
    supports_flash_attention: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ModelInfo:
    """A model identity plus only the facts observable without loading it."""

    model_ref: str
    source: str
    model_id: str
    local_path: Optional[str] = None
    architecture: Optional[str] = None
    parameter_count: Optional[int] = None
    weight_bytes: Optional[int] = None
    context_length: Optional[int] = None
    dtype: Optional[str] = None
    quantization: Optional[str] = None
    running: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RuntimeInfo:
    """A runtime's local availability, health, and execution evidence state."""

    name: str
    available: bool
    version: Optional[str] = None
    endpoint: Optional[str] = None
    healthy: bool = False
    verified: bool = False
    running_models: Tuple[str, ...] = ()
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EnvironmentSnapshot:
    """The complete set of observed facts used for one routing decision."""

    device: DeviceInfo
    model: ModelInfo
    runtimes: Dict[str, RuntimeInfo] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "device": self.device.to_dict(),
            "model": self.model.to_dict(),
            "runtimes": {
                name: runtime.to_dict()
                for name, runtime in sorted(self.runtimes.items())
            },
        }


@dataclass(frozen=True)
class WorkloadProfile:
    """The request shape and objective used to choose an execution plan."""

    input_tokens: int
    output_tokens: int
    batch_size: int = 1
    prefix_reuse_ratio: float = 0.0
    latency_sensitive: bool = False
    allow_cold_start: bool = False
    preferred_engines: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.input_tokens < 0 or self.output_tokens < 1:
            raise ValueError("input_tokens must be >= 0 and output_tokens must be >= 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if not 0.0 <= self.prefix_reuse_ratio <= 1.0:
            raise ValueError("prefix_reuse_ratio must be between 0 and 1")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RouteDecision:
    """A concrete engine/operator/backend plan plus its auditable receipt."""

    engine: str
    inference_backend: str
    operator: str
    preset: Optional[str]
    execution_overrides: Dict[str, Any]
    reasons: Tuple[str, ...]
    score: float
    receipt: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "engine": self.engine,
            "inference_backend": self.inference_backend,
            "operator": self.operator,
            "preset": self.preset,
            "execution_overrides": dict(self.execution_overrides),
            "reasons": list(self.reasons),
            "score": self.score,
            "receipt": self.receipt,
        }


class RouteSelectionError(RuntimeError):
    """Raised when no candidate is feasible under the observed environment."""

    def __init__(self, message: str, receipt: Dict[str, Any]) -> None:
        super().__init__(message)
        self.receipt = receipt
