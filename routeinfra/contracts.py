# SPDX-License-Identifier: Apache-2.0
"""Stable, serializable contracts shared by RouteInfra control-plane components."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Mapping, Optional, Sequence
from uuid import uuid4


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _aware(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware")
    return value.astimezone(timezone.utc)


def _iso(value: datetime) -> str:
    return _aware(value).isoformat().replace("+00:00", "Z")


def _jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return _iso(value)
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


class CapabilityState(str, Enum):
    VERIFIED = "verified"
    EXPERIMENTAL = "experimental"
    UNAVAILABLE = "unavailable"


class FailureCode(str, Enum):
    NO_FEASIBLE_PLAN = "no_feasible_plan"
    MODEL_ARTIFACT_INCOMPLETE = "model_artifact_incomplete"
    MODEL_NOT_REGISTERED = "model_not_registered"
    RUNTIME_NOT_INSTALLED = "runtime_not_installed"
    RUNTIME_UNHEALTHY = "runtime_unhealthy"
    RUNTIME_ABI_MISMATCH = "runtime_abi_mismatch"
    OPERATOR_UNSUPPORTED = "operator_unsupported"
    CAPABILITY_UNVERIFIED = "capability_unverified"
    CAPABILITY_EXPIRED = "capability_expired"
    QUALITY_UNVERIFIED = "quality_unverified"
    SLO_UNSATISFIABLE = "slo_unsatisfiable"
    INSUFFICIENT_MEMORY = "insufficient_memory"
    COLD_START_DEADLINE = "cold_start_deadline"
    LEASE_EXPIRED = "lease_expired"
    NODE_UNAVAILABLE = "node_unavailable"
    KV_LAYOUT_INCOMPATIBLE = "kv_layout_incompatible"
    INTERNAL_ERROR = "internal_error"
    DEPENDENCY_MISSING = "dependency_missing"
    DRIVER_INCOMPATIBLE = "driver_incompatible"
    DEVICE_UNSUPPORTED = "device_unsupported"
    PROTOCOL_INCOMPATIBLE = "protocol_incompatible"
    PLUGIN_NOT_FOUND = "plugin_not_found"
    COMPOSITION_UNVERIFIED = "composition_unverified"


@dataclass(frozen=True)
class SLOConstraints:
    max_ttft_ms: Optional[float] = None
    max_tpot_ms: Optional[float] = None
    max_latency_ms: Optional[float] = None
    max_memory_bytes: Optional[int] = None
    min_quality: Optional[float] = None
    max_cost: Optional[float] = None

    def __post_init__(self) -> None:
        for name in ("max_ttft_ms", "max_tpot_ms", "max_latency_ms", "max_cost"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be > 0")
        if self.max_memory_bytes is not None and self.max_memory_bytes <= 0:
            raise ValueError("max_memory_bytes must be > 0")
        if self.min_quality is not None and not 0.0 <= self.min_quality <= 1.0:
            raise ValueError("min_quality must be between 0 and 1")

    def to_dict(self) -> dict[str, Any]:
        return {key: value for key, value in asdict(self).items() if value is not None}


@dataclass(frozen=True)
class RouteRequest:
    request_id: str
    model_group: str
    prompt: str
    input_tokens: int
    output_tokens: int
    batch_size: int = 1
    tenant_id: str = "default"
    prefix_reuse_ratio: float = 0.0
    allow_cold_start: bool = True
    allow_quality_tradeoff: bool = False
    pinned_variant_id: Optional[str] = None
    preferred_engines: tuple[str, ...] = ()
    slo: SLOConstraints = field(default_factory=SLOConstraints)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    prompt_digest: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.request_id or not self.model_group:
            raise ValueError("request_id and model_group are required")
        if self.input_tokens < 0 or self.output_tokens < 1 or self.batch_size < 1:
            raise ValueError("invalid request token or batch dimensions")
        if not 0.0 <= self.prefix_reuse_ratio <= 1.0:
            raise ValueError("prefix_reuse_ratio must be between 0 and 1")

    @property
    def prompt_sha256(self) -> str:
        return self.prompt_digest or hashlib.sha256(self.prompt.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "model_group": self.model_group,
            "prompt_sha256": self.prompt_sha256,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "batch_size": self.batch_size,
            "tenant_id": self.tenant_id,
            "prefix_reuse_ratio": self.prefix_reuse_ratio,
            "allow_cold_start": self.allow_cold_start,
            "allow_quality_tradeoff": self.allow_quality_tradeoff,
            "pinned_variant_id": self.pinned_variant_id,
            "preferred_engines": list(self.preferred_engines),
            "slo": self.slo.to_dict(),
            "metadata": _jsonable(dict(self.metadata)),
        }


@dataclass(frozen=True)
class ModelVariant:
    variant_id: str
    model_id: str
    revision: str
    tokenizer_digest: str
    weight_digest: str
    architecture: str
    dtype: str
    quantization: Optional[str] = None
    source: str = "huggingface"
    model_group: str = "default"

    def __post_init__(self) -> None:
        required = (
            self.variant_id,
            self.model_id,
            self.revision,
            self.tokenizer_digest,
            self.weight_digest,
            self.architecture,
            self.dtype,
        )
        if any(not value for value in required):
            raise ValueError("model variant identity fields must be non-empty")

    @property
    def identity(self) -> str:
        raw = "|".join(
            (
                self.model_id,
                self.revision,
                self.tokenizer_digest,
                self.weight_digest,
                self.dtype,
                self.quantization or "none",
            )
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["identity"] = self.identity
        return payload


@dataclass(frozen=True)
class ExecutionProfile:
    profile_id: str
    engine: str
    backend: str
    device_kind: str
    compiler: str = "external"
    operator_set: tuple[str, ...] = ()
    cache_policy: Optional[str] = None
    scheduler_policy: Optional[str] = None
    kv_layout_fingerprint: Optional[str] = None
    options: Mapping[str, Any] = field(default_factory=dict)
    composition_id: Optional[str] = None
    component_bindings: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if not all((self.profile_id, self.engine, self.backend, self.device_kind)):
            raise ValueError("execution profile identity fields must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass(frozen=True)
class CapabilityReceipt:
    receipt_id: str
    node_id: str
    state: CapabilityState
    runtime_version: str
    runtime_fingerprint: str
    device_fingerprint: str
    model: Optional[ModelVariant]
    profile: Optional[ExecutionProfile]
    issued_at: datetime
    expires_at: datetime
    checks: Mapping[str, bool]
    metrics: Mapping[str, float] = field(default_factory=dict)
    failure_code: Optional[FailureCode] = None
    failure_detail: str = ""
    evidence_kind: str = "execution"

    @classmethod
    def create(
        cls,
        *,
        node_id: str,
        state: CapabilityState,
        runtime_version: str,
        runtime_fingerprint: str,
        device_fingerprint: str,
        model: Optional[ModelVariant],
        profile: Optional[ExecutionProfile],
        checks: Mapping[str, bool],
        issued_at: Optional[datetime] = None,
        valid_for: timedelta = timedelta(hours=24),
        metrics: Optional[Mapping[str, float]] = None,
        failure_code: Optional[FailureCode] = None,
        failure_detail: str = "",
    ) -> "CapabilityReceipt":
        if state is CapabilityState.UNAVAILABLE and failure_code is None:
            raise ValueError("unavailable capability receipt requires failure_code")
        if state is CapabilityState.VERIFIED:
            if model is None or profile is None:
                raise ValueError("verified capability receipt requires model and profile")
            if not checks.get("load") or not checks.get("generate"):
                raise ValueError("verified capability requires successful load and generate checks")
        start = _aware(issued_at or utc_now())
        if valid_for.total_seconds() <= 0:
            raise ValueError("valid_for must be positive")
        return cls(
            receipt_id=f"cap-{uuid4().hex}",
            node_id=node_id,
            state=state,
            runtime_version=runtime_version,
            runtime_fingerprint=runtime_fingerprint,
            device_fingerprint=device_fingerprint,
            model=model,
            profile=profile,
            issued_at=start,
            expires_at=start + valid_for,
            checks=dict(checks),
            metrics=dict(metrics or {}),
            failure_code=failure_code,
            failure_detail=failure_detail,
        )

    def is_valid_at(self, now: Optional[datetime] = None) -> bool:
        check_at = _aware(now or utc_now())
        return self.state is CapabilityState.VERIFIED and self.issued_at <= check_at <= self.expires_at

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass(frozen=True)
class QualityReceipt:
    receipt_id: str
    model_variant_id: str
    benchmark: str
    score: float
    metric: str
    dataset_digest: str
    issued_at: datetime
    expires_at: datetime
    sample_count: int

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError("quality score must be between 0 and 1")
        if self.sample_count < 1:
            raise ValueError("sample_count must be >= 1")

    def is_valid_at(self, now: Optional[datetime] = None) -> bool:
        check_at = _aware(now or utc_now())
        return self.issued_at <= check_at <= self.expires_at

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass(frozen=True)
class CandidateAssessment:
    node_id: str
    model_variant_id: str
    profile_id: str
    feasible: bool
    predicted: Mapping[str, float] = field(default_factory=dict)
    reasons: tuple[str, ...] = ()
    rejection_codes: tuple[FailureCode, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass(frozen=True)
class ExecutionPlan:
    plan_id: str
    request_id: str
    node_id: str
    agent_endpoint: str
    model: ModelVariant
    profile: ExecutionProfile
    issued_at: datetime
    expires_at: datetime
    cold_start: bool = False
    lease_id: Optional[str] = None
    signature: str = ""

    def unsigned_payload(self) -> dict[str, Any]:
        payload = self.to_dict()
        payload.pop("signature", None)
        return payload

    def is_expired(self, now: Optional[datetime] = None) -> bool:
        return _aware(now or utc_now()) > self.expires_at

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass(frozen=True)
class RouteReceipt:
    receipt_id: str
    request: Mapping[str, Any]
    candidates: Sequence[CandidateAssessment]
    selected_plan: Optional[ExecutionPlan]
    created_at: datetime
    failure_code: Optional[FailureCode] = None
    shadow_plan: Optional[Mapping[str, Any]] = None
    observed: Mapping[str, Any] = field(default_factory=dict)
    device_snapshot: Mapping[str, Any] = field(default_factory=dict)
    plugin_candidates: Sequence[Mapping[str, Any]] = field(default_factory=tuple)
    composition_candidates: Sequence[Mapping[str, Any]] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


def model_variant_from_dict(payload: Mapping[str, Any]) -> ModelVariant:
    values = dict(payload)
    values.pop("identity", None)
    return ModelVariant(**values)


def execution_profile_from_dict(payload: Mapping[str, Any]) -> ExecutionProfile:
    values = dict(payload)
    values["operator_set"] = tuple(values.get("operator_set") or ())
    values["component_bindings"] = tuple(dict(item) for item in values.get("component_bindings") or ())
    return ExecutionProfile(**values)


def execution_plan_from_dict(payload: Mapping[str, Any]) -> ExecutionPlan:
    values = dict(payload)
    return ExecutionPlan(
        plan_id=str(values["plan_id"]),
        request_id=str(values["request_id"]),
        node_id=str(values["node_id"]),
        agent_endpoint=str(values["agent_endpoint"]),
        model=model_variant_from_dict(values["model"]),
        profile=execution_profile_from_dict(values["profile"]),
        issued_at=datetime.fromisoformat(str(values["issued_at"]).replace("Z", "+00:00")),
        expires_at=datetime.fromisoformat(str(values["expires_at"]).replace("Z", "+00:00")),
        cold_start=bool(values.get("cold_start", False)),
        lease_id=values.get("lease_id"),
        signature=str(values.get("signature") or ""),
    )


def route_request_from_dict(payload: Mapping[str, Any]) -> RouteRequest:
    values = dict(payload)
    return RouteRequest(
        request_id=str(values["request_id"]),
        model_group=str(values["model_group"]),
        prompt=str(values.get("prompt") or ""),
        prompt_digest=str(values.get("prompt_sha256") or "") or None,
        input_tokens=int(values["input_tokens"]),
        output_tokens=int(values["output_tokens"]),
        batch_size=int(values.get("batch_size") or 1),
        tenant_id=str(values.get("tenant_id") or "default"),
        prefix_reuse_ratio=float(values.get("prefix_reuse_ratio") or 0.0),
        allow_cold_start=bool(values.get("allow_cold_start", True)),
        allow_quality_tradeoff=bool(values.get("allow_quality_tradeoff", False)),
        pinned_variant_id=values.get("pinned_variant_id"),
        preferred_engines=tuple(values.get("preferred_engines") or ()),
        slo=SLOConstraints(**dict(values.get("slo") or {})),
        metadata=dict(values.get("metadata") or {}),
    )


def quality_receipt_from_dict(payload: Mapping[str, Any]) -> QualityReceipt:
    values = dict(payload)
    return QualityReceipt(
        receipt_id=str(values["receipt_id"]),
        model_variant_id=str(values["model_variant_id"]),
        benchmark=str(values["benchmark"]),
        score=float(values["score"]),
        metric=str(values["metric"]),
        dataset_digest=str(values["dataset_digest"]),
        issued_at=datetime.fromisoformat(str(values["issued_at"]).replace("Z", "+00:00")),
        expires_at=datetime.fromisoformat(str(values["expires_at"]).replace("Z", "+00:00")),
        sample_count=int(values["sample_count"]),
    )


def capability_receipt_from_dict(payload: Mapping[str, Any]) -> CapabilityReceipt:
    values = dict(payload)
    return CapabilityReceipt(
        receipt_id=str(values["receipt_id"]),
        node_id=str(values["node_id"]),
        state=CapabilityState(values["state"]),
        runtime_version=str(values["runtime_version"]),
        runtime_fingerprint=str(values["runtime_fingerprint"]),
        device_fingerprint=str(values["device_fingerprint"]),
        model=model_variant_from_dict(values["model"]) if values.get("model") else None,
        profile=execution_profile_from_dict(values["profile"]) if values.get("profile") else None,
        issued_at=datetime.fromisoformat(str(values["issued_at"]).replace("Z", "+00:00")),
        expires_at=datetime.fromisoformat(str(values["expires_at"]).replace("Z", "+00:00")),
        checks=dict(values.get("checks") or {}),
        metrics=dict(values.get("metrics") or {}),
        failure_code=FailureCode(values["failure_code"]) if values.get("failure_code") else None,
        failure_detail=str(values.get("failure_detail") or ""),
        evidence_kind=str(values.get("evidence_kind") or "execution"),
    )
