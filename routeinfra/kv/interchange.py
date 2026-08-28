# SPDX-License-Identifier: Apache-2.0
"""Backend-neutral KV interchange contracts with fail-closed compatibility."""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from threading import RLock
from typing import Callable, Optional

from routeinfra.contracts import CapabilityState, FailureCode


class KVIntegrityError(ValueError):
    pass


@dataclass(frozen=True)
class KVLayout:
    engine: str
    model_identity: str
    tokenizer_digest: str
    num_layers: int
    num_kv_heads: int
    head_dim: int
    block_size: int
    dtype: str
    layout: str
    position_encoding: str
    version: str = "1"

    def __post_init__(self) -> None:
        if not all(
            (
                self.engine,
                self.model_identity,
                self.tokenizer_digest,
                self.dtype,
                self.layout,
                self.position_encoding,
            )
        ):
            raise ValueError("KV layout identity fields must be non-empty")
        if min(self.num_layers, self.num_kv_heads, self.head_dim, self.block_size) <= 0:
            raise ValueError("KV layout dimensions must be positive")

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict:
        return {**asdict(self), "fingerprint": self.fingerprint}


@dataclass(frozen=True)
class KVCapability:
    engine: str
    can_export: bool
    can_import: bool
    tensor_access: bool = True
    protocol_version: str = "1"


@dataclass(frozen=True)
class KVCompatibility:
    state: CapabilityState
    reason: str
    failure_code: Optional[FailureCode] = None
    converter_name: Optional[str] = None


def _checksum(key: str, layout: KVLayout, payload: bytes) -> str:
    digest = hashlib.sha256()
    digest.update(key.encode("utf-8"))
    digest.update(layout.fingerprint.encode("ascii"))
    digest.update(payload)
    return digest.hexdigest()


@dataclass(frozen=True)
class KVEnvelope:
    key: str
    layout: KVLayout
    payload: bytes
    checksum: str
    matched_tokens: int = 0
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    )

    @classmethod
    def create(
        cls,
        key: str,
        layout: KVLayout,
        payload: bytes,
        *,
        matched_tokens: int = 0,
    ) -> "KVEnvelope":
        if not key:
            raise ValueError("KV envelope key is required")
        data = bytes(payload)
        return cls(
            key=key,
            layout=layout,
            payload=data,
            checksum=_checksum(key, layout, data),
            matched_tokens=max(0, int(matched_tokens)),
        )

    def verify(self) -> None:
        expected = _checksum(self.key, self.layout, self.payload)
        if not self.checksum or expected != self.checksum:
            raise KVIntegrityError("KV envelope checksum does not match key, layout, and payload")

    def to_dict(self) -> dict:
        self.verify()
        return {
            "key": self.key,
            "layout": self.layout.to_dict(),
            "payload_base64": base64.b64encode(self.payload).decode("ascii"),
            "checksum": self.checksum,
            "matched_tokens": self.matched_tokens,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "KVEnvelope":
        layout_values = dict(payload["layout"])
        layout_values.pop("fingerprint", None)
        envelope = cls(
            key=str(payload["key"]),
            layout=KVLayout(**layout_values),
            payload=base64.b64decode(payload["payload_base64"], validate=True),
            checksum=str(payload["checksum"]),
            matched_tokens=int(payload.get("matched_tokens") or 0),
            created_at=str(payload.get("created_at") or ""),
        )
        envelope.verify()
        return envelope


ConverterFunction = Callable[[bytes, KVLayout, KVLayout], bytes]


@dataclass(frozen=True)
class _Converter:
    name: str
    source_engine: str
    target_engine: str
    converter: ConverterFunction
    validated_model_identities: frozenset[str]


class KVConverterRegistry:
    def __init__(self) -> None:
        self._converters: dict[tuple[str, str], _Converter] = {}

    def register(
        self,
        source_engine: str,
        target_engine: str,
        *,
        name: str,
        converter: ConverterFunction,
        validated_model_identities: set[str],
    ) -> None:
        if source_engine == target_engine:
            raise ValueError("same-engine KV transfer does not require a converter")
        if not validated_model_identities:
            raise ValueError("cross-engine converter requires validated model identities")
        self._converters[(source_engine, target_engine)] = _Converter(
            name=name,
            source_engine=source_engine,
            target_engine=target_engine,
            converter=converter,
            validated_model_identities=frozenset(validated_model_identities),
        )

    def get(self, source: KVLayout, target: KVLayout) -> Optional[_Converter]:
        converter = self._converters.get((source.engine, target.engine))
        if converter is None or source.model_identity not in converter.validated_model_identities:
            return None
        return converter

    def convert(self, envelope: KVEnvelope, target: KVLayout) -> KVEnvelope:
        envelope.verify()
        converter = self.get(envelope.layout, target)
        if converter is None:
            raise ValueError("no model-validated KV converter is registered")
        compatibility = _semantic_compatibility(envelope.layout, target)
        if compatibility is not None:
            raise ValueError(compatibility)
        converted = converter.converter(envelope.payload, envelope.layout, target)
        return KVEnvelope.create(
            envelope.key,
            target,
            converted,
            matched_tokens=envelope.matched_tokens,
        )


def _semantic_compatibility(source: KVLayout, target: KVLayout) -> Optional[str]:
    fields = (
        "model_identity",
        "tokenizer_digest",
        "num_layers",
        "num_kv_heads",
        "head_dim",
        "dtype",
        "position_encoding",
    )
    mismatched = [field_name for field_name in fields if getattr(source, field_name) != getattr(target, field_name)]
    return "incompatible KV semantics: " + ", ".join(mismatched) if mismatched else None


def assess_kv_compatibility(
    source: KVLayout,
    target: KVLayout,
    source_capability: KVCapability,
    target_capability: KVCapability,
    *,
    registry: Optional[KVConverterRegistry] = None,
) -> KVCompatibility:
    if source_capability.engine != source.engine or target_capability.engine != target.engine:
        return KVCompatibility(
            CapabilityState.UNAVAILABLE,
            "KV capability is not bound to the requested engine",
            FailureCode.KV_LAYOUT_INCOMPATIBLE,
        )
    if not source_capability.can_export or not target_capability.can_import:
        return KVCompatibility(
            CapabilityState.UNAVAILABLE,
            "source cannot export or target cannot import KV tensors",
            FailureCode.KV_LAYOUT_INCOMPATIBLE,
        )
    if source.engine == target.engine:
        if source.fingerprint == target.fingerprint:
            return KVCompatibility(CapabilityState.VERIFIED, "exact same-engine KV layout match")
        return KVCompatibility(
            CapabilityState.UNAVAILABLE,
            "same-engine KV transfer requires an exact layout fingerprint",
            FailureCode.KV_LAYOUT_INCOMPATIBLE,
        )
    if not source_capability.tensor_access or not target_capability.tensor_access:
        return KVCompatibility(
            CapabilityState.UNAVAILABLE,
            "cross-engine KV conversion requires tensor access on both runtimes",
            FailureCode.KV_LAYOUT_INCOMPATIBLE,
        )
    semantic_error = _semantic_compatibility(source, target)
    if semantic_error:
        return KVCompatibility(
            CapabilityState.UNAVAILABLE,
            semantic_error,
            FailureCode.KV_LAYOUT_INCOMPATIBLE,
        )
    converter = registry.get(source, target) if registry is not None else None
    if converter is None:
        return KVCompatibility(
            CapabilityState.UNAVAILABLE,
            "no model-validated cross-engine KV converter",
            FailureCode.KV_LAYOUT_INCOMPATIBLE,
        )
    return KVCompatibility(
        CapabilityState.EXPERIMENTAL,
        "model-validated cross-engine converter is available",
        converter_name=converter.name,
    )


class InMemoryKVTransport:
    """Reference KV transport used by standalone agents and protocol tests."""

    def __init__(self) -> None:
        self._items: dict[str, KVEnvelope] = {}
        self._lock = RLock()

    def put(self, envelope: KVEnvelope) -> None:
        envelope.verify()
        with self._lock:
            self._items[envelope.key] = envelope

    def get(self, key: str) -> KVEnvelope:
        with self._lock:
            envelope = self._items[key]
        envelope.verify()
        return envelope

    def delete(self, key: str) -> bool:
        with self._lock:
            return self._items.pop(key, None) is not None
