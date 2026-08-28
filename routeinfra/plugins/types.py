# SPDX-License-Identifier: Apache-2.0
"""Stable contracts for RouteInfra component plugins and device evidence."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Mapping, Optional, Sequence
from uuid import uuid4

from routeinfra.contracts import (
    CapabilityState,
    ExecutionProfile,
    FailureCode,
    ModelVariant,
    utc_now,
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


def _parse_datetime(value: Any) -> datetime:
    parsed = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware")
    return parsed.astimezone(timezone.utc)


class ComponentRole(str, Enum):
    ENGINE = "engine"
    SCHEDULER = "scheduler"
    KV_STORE = "kv_store"
    KV_TRANSPORT = "kv_transport"
    MEMORY_TIER = "memory_tier"
    KERNEL_PROVIDER = "kernel_provider"
    COLLECTIVE_PROVIDER = "collective_provider"
    DEVICE_BACKEND = "device_backend"


class PluginState(str, Enum):
    AVAILABLE = "available"
    EXECUTABLE = "executable"
    VERIFIED = "verified"
    EXPERIMENTAL = "experimental"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class DeviceSnapshot:
    device_id: str
    vendor: str
    device_family: str
    device_kind: str
    driver_version: str = ""
    runtime_version: str = ""
    compute_capability: Optional[str] = None
    total_memory_bytes: Optional[int] = None
    free_memory_bytes: Optional[int] = None
    numas: tuple[str, ...] = ()
    topology: Mapping[str, Any] = field(default_factory=dict)
    supported_dtypes: tuple[str, ...] = ()
    supported_kernels: tuple[str, ...] = ()
    supported_collectives: tuple[str, ...] = ()
    temperature_c: Optional[float] = None
    power_w: Optional[float] = None
    throttled: bool = False
    observed_at: datetime = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        if not all((self.device_id, self.vendor, self.device_family, self.device_kind)):
            raise ValueError("device identity fields must be non-empty")
        for name in ("total_memory_bytes", "free_memory_bytes"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"{name} must be >= 0")
        if self.total_memory_bytes is not None and self.free_memory_bytes is not None:
            if self.free_memory_bytes > self.total_memory_bytes:
                raise ValueError("free memory cannot exceed total memory")
        if self.observed_at.tzinfo is None:
            raise ValueError("observed_at must be timezone-aware")

    @property
    def fingerprint(self) -> str:
        payload = _jsonable(asdict(self))
        payload.pop("observed_at", None)
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {**_jsonable(asdict(self)), "fingerprint": self.fingerprint}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "DeviceSnapshot":
        values = dict(payload)
        values.pop("fingerprint", None)
        for key in ("numas", "supported_dtypes", "supported_kernels", "supported_collectives"):
            values[key] = tuple(values.get(key) or ())
        values["topology"] = dict(values.get("topology") or {})
        values["observed_at"] = _parse_datetime(values.get("observed_at") or utc_now())
        return cls(**values)


@dataclass(frozen=True)
class DeviceCapabilityReceipt:
    receipt_id: str
    device_fingerprint: str
    state: CapabilityState
    issued_at: datetime
    expires_at: datetime
    checks: Mapping[str, bool]
    metrics: Mapping[str, float] = field(default_factory=dict)
    failure_code: Optional[FailureCode] = None
    failure_detail: str = ""
    evidence_kind: str = "device_probe"

    @classmethod
    def create(
        cls,
        *,
        snapshot: DeviceSnapshot,
        state: CapabilityState,
        checks: Mapping[str, bool],
        issued_at: Optional[datetime] = None,
        valid_for: timedelta = timedelta(hours=1),
        metrics: Optional[Mapping[str, float]] = None,
        failure_code: Optional[FailureCode] = None,
        failure_detail: str = "",
    ) -> "DeviceCapabilityReceipt":
        if state is CapabilityState.VERIFIED and not all(checks.values()):
            raise ValueError("verified device capability requires successful checks")
        if state is CapabilityState.UNAVAILABLE and failure_code is None:
            raise ValueError("unavailable device receipt requires failure_code")
        if valid_for.total_seconds() <= 0:
            raise ValueError("valid_for must be positive")
        start = (issued_at or utc_now()).astimezone(timezone.utc)
        return cls(
            receipt_id=f"device-cap-{uuid4().hex}",
            device_fingerprint=snapshot.fingerprint,
            state=state,
            issued_at=start,
            expires_at=start + valid_for,
            checks=dict(checks),
            metrics=dict(metrics or {}),
            failure_code=failure_code,
            failure_detail=failure_detail,
        )

    def is_valid_at(self, now: Optional[datetime] = None) -> bool:
        timestamp = (now or utc_now()).astimezone(timezone.utc)
        return self.state is CapabilityState.VERIFIED and self.issued_at <= timestamp <= self.expires_at

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "DeviceCapabilityReceipt":
        values = dict(payload)
        values["state"] = CapabilityState(values["state"])
        values["failure_code"] = (
            FailureCode(values["failure_code"]) if values.get("failure_code") else None
        )
        values["issued_at"] = _parse_datetime(values["issued_at"])
        values["expires_at"] = _parse_datetime(values["expires_at"])
        values["checks"] = dict(values.get("checks") or {})
        values["metrics"] = dict(values.get("metrics") or {})
        return cls(**values)


@dataclass(frozen=True)
class RoutePluginManifest:
    plugin_id: str
    version: str
    license: str
    source_repository: str
    roles: tuple[ComponentRole, ...]
    dependencies: tuple[str, ...] = ()
    external_commands: tuple[str, ...] = ()
    abi_requirements: tuple[str, ...] = ()
    driver_requirements: tuple[str, ...] = ()
    topology_requirements: Mapping[str, Any] = field(default_factory=dict)
    provides_protocols: tuple[str, ...] = ()
    requires_protocols: tuple[str, ...] = ()
    supported_devices: tuple[str, ...] = ()
    supported_runtimes: tuple[str, ...] = ()
    supported_runtime_versions: tuple[str, ...] = ()
    supported_driver_versions: tuple[str, ...] = ()
    supported_architectures: tuple[str, ...] = ()
    supported_dtypes: tuple[str, ...] = ()
    supported_kv_layouts: tuple[str, ...] = ()
    lifecycle: tuple[str, ...] = ("probe", "health_check", "load", "unload")
    failure_policy: str = "fail_closed"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not all((self.plugin_id, self.version, self.license, self.source_repository)):
            raise ValueError("plugin identity fields must be non-empty")
        if not self.roles:
            raise ValueError("plugin manifest roles must declare at least one role")
        if self.failure_policy != "fail_closed":
            raise ValueError("RouteInfra plugins must use fail_closed failure policy")

    @property
    def fingerprint(self) -> str:
        encoded = json.dumps(_jsonable(asdict(self)), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def supports(self, *, device: DeviceSnapshot, model: ModelVariant, profile: ExecutionProfile) -> bool:
        def matches(values: tuple[str, ...], value: str) -> bool:
            return not values or value.lower() in {item.lower() for item in values}

        return (
            matches(self.supported_devices, device.device_kind)
            and matches(self.supported_runtimes, profile.engine)
            and matches(self.supported_runtime_versions, device.runtime_version)
            and matches(self.supported_driver_versions, device.driver_version)
            and matches(self.supported_architectures, model.architecture)
            and matches(self.supported_dtypes, model.dtype)
            and matches(
                self.supported_kv_layouts,
                profile.kv_layout_fingerprint or "",
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {**_jsonable(asdict(self)), "fingerprint": self.fingerprint}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RoutePluginManifest":
        values = dict(payload)
        values.pop("fingerprint", None)
        values["roles"] = tuple(ComponentRole(item) for item in values.get("roles") or ())
        for key in (
            "dependencies",
            "external_commands",
            "abi_requirements",
            "driver_requirements",
            "provides_protocols",
            "requires_protocols",
            "supported_devices",
            "supported_runtimes",
            "supported_runtime_versions",
            "supported_driver_versions",
            "supported_architectures",
            "supported_dtypes",
            "supported_kv_layouts",
            "lifecycle",
        ):
            values[key] = tuple(values.get(key) or ())
        values["topology_requirements"] = dict(values.get("topology_requirements") or {})
        values["metadata"] = dict(values.get("metadata") or {})
        return cls(**values)


@dataclass(frozen=True)
class PluginProbeResult:
    plugin_id: str
    version: str
    state: PluginState
    checks: Mapping[str, bool] = field(default_factory=dict)
    detail: str = ""
    failure_code: Optional[FailureCode] = None
    observed_at: datetime = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PluginProbeResult":
        values = dict(payload)
        values["state"] = PluginState(values["state"])
        values["failure_code"] = (
            FailureCode(values["failure_code"]) if values.get("failure_code") else None
        )
        values["observed_at"] = _parse_datetime(values.get("observed_at") or utc_now())
        return cls(**values)


@dataclass(frozen=True)
class ComponentBinding:
    role: ComponentRole
    plugin_id: str
    plugin_version: str
    endpoint: Optional[str] = None
    options: Mapping[str, Any] = field(default_factory=dict)
    source_engine: Optional[str] = None
    target_engine: Optional[str] = None
    model_identity: Optional[str] = None
    tokenizer_digest: Optional[str] = None
    kv_layout_fingerprint: Optional[str] = None
    device_fingerprint: Optional[str] = None
    runtime_fingerprint: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.plugin_id or not self.plugin_version:
            raise ValueError("component binding requires plugin identity")

    @property
    def identity(self) -> str:
        encoded = json.dumps(_jsonable(asdict(self)), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {**_jsonable(asdict(self)), "identity": self.identity}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ComponentBinding":
        values = dict(payload)
        values.pop("identity", None)
        values["role"] = ComponentRole(values["role"])
        values["options"] = dict(values.get("options") or {})
        return cls(**values)


@dataclass(frozen=True)
class ExecutionComposition:
    composition_id: str
    model: ModelVariant
    profile: ExecutionProfile
    bindings: tuple[ComponentBinding, ...]
    compile_options: Mapping[str, Any] = field(default_factory=dict)
    request_options: Mapping[str, Any] = field(default_factory=dict)
    protocol_version: str = "routeinfra.composition.v1"

    def __post_init__(self) -> None:
        roles = [binding.role for binding in self.bindings]
        if len(roles) != len(set(roles)):
            raise ValueError("an execution composition may bind each component role once")

    @property
    def identity(self) -> str:
        payload = {
            "model": self.model.to_dict(),
            "profile": self.profile.to_dict(),
            "bindings": [binding.to_dict() for binding in self.bindings],
            "compile_options": self.compile_options,
            "request_options": self.request_options,
            "protocol_version": self.protocol_version,
        }
        encoded = json.dumps(_jsonable(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def binding(self, role: ComponentRole) -> Optional[ComponentBinding]:
        return next((item for item in self.bindings if item.role is role), None)

    def to_profile(self) -> ExecutionProfile:
        options = dict(self.profile.options)
        options.update(
            {
                "routeinfra_composition_id": self.composition_id,
                "routeinfra_manifest_fingerprints": {
                    binding.plugin_id: binding.options.get("manifest_fingerprint")
                    for binding in self.bindings
                    if binding.options.get("manifest_fingerprint")
                },
            }
        )
        return replace(
            self.profile,
            options=options,
            composition_id=self.composition_id,
            component_bindings=tuple(binding.to_dict() for binding in self.bindings),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "composition_id": self.composition_id,
            "identity": self.identity,
            "model": self.model.to_dict(),
            "profile": self.profile.to_dict(),
            "bindings": [binding.to_dict() for binding in self.bindings],
            "compile_options": _jsonable(dict(self.compile_options)),
            "request_options": _jsonable(dict(self.request_options)),
            "protocol_version": self.protocol_version,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ExecutionComposition":
        from routeinfra.contracts import model_variant_from_dict, execution_profile_from_dict

        values = dict(payload)
        return cls(
            composition_id=str(values["composition_id"]),
            model=model_variant_from_dict(values["model"]),
            profile=execution_profile_from_dict(values["profile"]),
            bindings=tuple(ComponentBinding.from_dict(item) for item in values.get("bindings") or ()),
            compile_options=dict(values.get("compile_options") or {}),
            request_options=dict(values.get("request_options") or {}),
            protocol_version=str(values.get("protocol_version") or "routeinfra.composition.v1"),
        )


@dataclass(frozen=True)
class ComponentRoutePolicy:
    allowed_plugins: tuple[str, ...] = ()
    denied_plugins: tuple[str, ...] = ()
    preferred_plugins: tuple[str, ...] = ()
    allowed_device_kinds: tuple[str, ...] = ()
    allow_experimental: bool = False
    allow_cold_start: bool = False
    allow_cross_engine_kv: bool = False
    tenant_id: str = "default"

    def allows_plugin(self, plugin_id: str) -> bool:
        normalized = plugin_id.lower()
        if normalized in {item.lower() for item in self.denied_plugins}:
            return False
        if self.allowed_plugins and normalized not in {item.lower() for item in self.allowed_plugins}:
            return False
        return True

    def allows_device(self, device_kind: str) -> bool:
        return not self.allowed_device_kinds or device_kind.lower() in {
            item.lower() for item in self.allowed_device_kinds
        }

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ComponentRoutePolicy":
        values = dict(payload)
        for key in (
            "allowed_plugins",
            "denied_plugins",
            "preferred_plugins",
            "allowed_device_kinds",
        ):
            values[key] = tuple(values.get(key) or ())
        return cls(**values)


@dataclass(frozen=True)
class CompositionReceipt:
    receipt_id: str
    composition_id: str
    state: CapabilityState
    node_id: str
    device_fingerprint: str
    model_identity: str
    plugin_receipt_ids: tuple[str, ...]
    checks: Mapping[str, bool]
    issued_at: datetime
    expires_at: datetime
    rejection_codes: tuple[FailureCode, ...] = ()
    failure_detail: str = ""
    evidence_kind: str = "composition"
    plugin_probes: tuple[Mapping[str, Any], ...] = ()
    compatibility: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        *,
        composition_id: str,
        state: CapabilityState,
        node_id: str,
        device_fingerprint: str,
        model_identity: str,
        plugin_receipt_ids: Sequence[str],
        checks: Mapping[str, bool],
        issued_at: Optional[datetime] = None,
        valid_for: timedelta = timedelta(minutes=30),
        rejection_codes: Sequence[FailureCode] = (),
        failure_detail: str = "",
        plugin_probes: Sequence[Mapping[str, Any]] = (),
        compatibility: Optional[Mapping[str, Any]] = None,
    ) -> "CompositionReceipt":
        if state is CapabilityState.VERIFIED and (not all(checks.values()) or rejection_codes):
            raise ValueError("verified composition requires successful checks and no rejections")
        if state is CapabilityState.UNAVAILABLE and not rejection_codes:
            raise ValueError("unavailable composition requires rejection codes")
        if valid_for.total_seconds() <= 0:
            raise ValueError("valid_for must be positive")
        start = (issued_at or utc_now()).astimezone(timezone.utc)
        return cls(
            receipt_id=f"composition-cap-{uuid4().hex}",
            composition_id=composition_id,
            state=state,
            node_id=node_id,
            device_fingerprint=device_fingerprint,
            model_identity=model_identity,
            plugin_receipt_ids=tuple(plugin_receipt_ids),
            checks=dict(checks),
            issued_at=start,
            expires_at=start + valid_for,
            rejection_codes=tuple(rejection_codes),
            failure_detail=failure_detail,
            plugin_probes=tuple(dict(item) for item in plugin_probes),
            compatibility=dict(compatibility or {}),
        )

    def is_valid_at(self, now: Optional[datetime] = None) -> bool:
        timestamp = (now or utc_now()).astimezone(timezone.utc)
        return self.state is CapabilityState.VERIFIED and self.issued_at <= timestamp <= self.expires_at

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CompositionReceipt":
        values = dict(payload)
        values["state"] = CapabilityState(values["state"])
        values["plugin_receipt_ids"] = tuple(values.get("plugin_receipt_ids") or ())
        values["rejection_codes"] = tuple(
            FailureCode(item) for item in values.get("rejection_codes") or ()
        )
        values["plugin_probes"] = tuple(dict(item) for item in values.get("plugin_probes") or ())
        values["compatibility"] = dict(values.get("compatibility") or {})
        values["issued_at"] = _parse_datetime(values["issued_at"])
        values["expires_at"] = _parse_datetime(values["expires_at"])
        return cls(**values)
