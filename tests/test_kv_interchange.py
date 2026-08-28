from __future__ import annotations

import pytest

from routeinfra.contracts import CapabilityState, FailureCode
from routeinfra.kv import (
    InMemoryKVTransport,
    KVCapability,
    KVConverterRegistry,
    KVEnvelope,
    KVIntegrityError,
    KVLayout,
    assess_kv_compatibility,
)


def _layout(engine: str, *, tokenizer: str = "tok", layout: str = "bhsd") -> KVLayout:
    return KVLayout(
        engine=engine,
        model_identity="model-identity",
        tokenizer_digest=tokenizer,
        num_layers=2,
        num_kv_heads=4,
        head_dim=8,
        block_size=16,
        dtype="float16",
        layout=layout,
        position_encoding="rope",
    )


def test_same_engine_exact_layout_is_verified_and_round_trips_payload() -> None:
    layout = _layout("fusion_infer")
    capability = KVCapability(engine="fusion_infer", can_export=True, can_import=True)
    compatibility = assess_kv_compatibility(layout, layout, capability, capability)
    transport = InMemoryKVTransport()
    envelope = KVEnvelope.create("prefix-a", layout, b"real-kv-bytes", matched_tokens=16)

    transport.put(envelope)
    loaded = transport.get("prefix-a")

    assert compatibility.state is CapabilityState.VERIFIED
    assert loaded.payload == b"real-kv-bytes"
    loaded.verify()


def test_same_engine_rejects_tokenizer_or_layout_mismatch() -> None:
    capability = KVCapability(engine="fusion_infer", can_export=True, can_import=True)

    compatibility = assess_kv_compatibility(
        _layout("fusion_infer"),
        _layout("fusion_infer", tokenizer="other"),
        capability,
        capability,
    )

    assert compatibility.state is CapabilityState.UNAVAILABLE
    assert compatibility.failure_code is FailureCode.KV_LAYOUT_INCOMPATIBLE


def test_cross_engine_converter_remains_experimental_and_model_bound() -> None:
    source = _layout("fusion_infer")
    target = _layout("vllm")
    registry = KVConverterRegistry()
    registry.register(
        "fusion_infer",
        "vllm",
        name="identity-test-converter",
        converter=lambda payload, source_layout, target_layout: payload,
        validated_model_identities={"model-identity"},
    )
    source_capability = KVCapability(engine="fusion_infer", can_export=True, can_import=True)
    target_capability = KVCapability(engine="vllm", can_export=True, can_import=True)

    compatibility = assess_kv_compatibility(
        source, target, source_capability, target_capability, registry=registry
    )
    converted = registry.convert(KVEnvelope.create("key", source, b"kv"), target)

    assert compatibility.state is CapabilityState.EXPERIMENTAL
    assert converted.layout.engine == "vllm"
    assert converted.payload == b"kv"


@pytest.mark.parametrize("engine", ["ollama", "tensorrt_llm"])
def test_opaque_runtimes_explicitly_reject_kv_export(engine) -> None:
    source_capability = KVCapability(engine=engine, can_export=False, can_import=False)
    target_capability = KVCapability(engine="fusion_infer", can_export=True, can_import=True)

    compatibility = assess_kv_compatibility(
        _layout(engine), _layout("fusion_infer"), source_capability, target_capability
    )

    assert compatibility.state is CapabilityState.UNAVAILABLE


def test_kv_envelope_detects_payload_corruption() -> None:
    envelope = KVEnvelope.create("key", _layout("fusion_infer"), b"good")
    corrupted = KVEnvelope(
        key=envelope.key,
        layout=envelope.layout,
        payload=b"bad",
        checksum=envelope.checksum,
        matched_tokens=envelope.matched_tokens,
    )

    with pytest.raises(KVIntegrityError):
        corrupted.verify()
