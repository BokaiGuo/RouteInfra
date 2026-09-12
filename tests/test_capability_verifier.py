from __future__ import annotations

from datetime import datetime, timezone

from routeinfra.contracts import CapabilityState, ExecutionProfile, FailureCode, ModelVariant
from routeinfra.evidence import CapabilityVerifier, classify_execution_failure


NOW = datetime(2026, 8, 27, tzinfo=timezone.utc)


def _model() -> ModelVariant:
    return ModelVariant(
        variant_id="tiny",
        model_id="tiny",
        revision="rev",
        tokenizer_digest="tok",
        weight_digest="weights",
        architecture="qwen2",
        dtype="float32",
    )


def _profile() -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="fusion-cpu",
        engine="fusion_infer",
        backend="torch",
        device_kind="cpu",
    )


def test_capability_verifier_requires_real_load_and_generate() -> None:
    events = []
    verifier = CapabilityVerifier()

    receipt = verifier.verify(
        node_id="node-a",
        runtime_version="0.1",
        runtime_fingerprint="fusion:0.1",
        device_fingerprint="cpu",
        model=_model(),
        profile=_profile(),
        load=lambda: events.append("load") or {"runtime": True},
        generate=lambda runtime: events.append("generate") or {"throughput_tps": 10.0},
        unload=lambda runtime: events.append("unload"),
        issued_at=NOW,
    )

    assert events == ["load", "generate", "unload"]
    assert receipt.state is CapabilityState.VERIFIED
    assert receipt.checks == {"load": True, "generate": True}
    assert receipt.metrics["throughput_tps"] == 10.0


def test_capability_verifier_records_abi_failure_without_raising() -> None:
    verifier = CapabilityVerifier()

    receipt = verifier.verify(
        node_id="node-a",
        runtime_version="1.0",
        runtime_fingerprint="trt:1.0",
        device_fingerprint="gpu",
        model=_model(),
        profile=_profile(),
        load=lambda: (_ for _ in ()).throw(RuntimeError("undefined symbol: c10::cuda::SetDevice")),
        generate=lambda runtime: {},
        issued_at=NOW,
    )

    assert receipt.state is CapabilityState.UNAVAILABLE
    assert receipt.failure_code is FailureCode.RUNTIME_ABI_MISMATCH
    assert receipt.checks == {"load": False, "generate": False}


def test_execution_failure_classifies_unsupported_operator() -> None:
    assert classify_execution_failure(
        NotImplementedError("NYI: embedding dimension must be at least 16; got head dimension 8")
    ) is FailureCode.OPERATOR_UNSUPPORTED
    assert classify_execution_failure(
        ValueError("Head size 8 is not supported by TritonAttention")
    ) is FailureCode.OPERATOR_UNSUPPORTED
