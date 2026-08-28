from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from routeinfra.contracts import (
    CapabilityReceipt,
    CapabilityState,
    ExecutionProfile,
    FailureCode,
    ModelVariant,
    RouteRequest,
    SLOConstraints,
)


def test_route_request_persists_prompt_fingerprint_not_prompt() -> None:
    request = RouteRequest(
        request_id="req-1",
        model_group="chat",
        prompt="private prompt",
        input_tokens=12,
        output_tokens=8,
        slo=SLOConstraints(max_ttft_ms=250.0, min_quality=0.8),
    )

    payload = request.to_dict()

    assert "prompt" not in payload
    assert payload["prompt_sha256"]
    assert payload["slo"]["max_ttft_ms"] == 250.0


def test_capability_receipt_expires_and_is_bound_to_exact_runtime_identity() -> None:
    now = datetime(2026, 8, 27, tzinfo=timezone.utc)
    variant = ModelVariant(
        variant_id="qwen2-bf16",
        model_id="Qwen/Qwen2-7B",
        revision="abc123",
        tokenizer_digest="tok123",
        weight_digest="weight123",
        architecture="qwen2",
        dtype="bfloat16",
    )
    profile = ExecutionProfile(
        profile_id="vllm-cuda",
        engine="vllm",
        backend="cuda",
        device_kind="cuda",
    )
    receipt = CapabilityReceipt.create(
        node_id="node-a",
        state=CapabilityState.VERIFIED,
        runtime_version="0.11.0",
        runtime_fingerprint="vllm:0.11.0:cuda12.8",
        device_fingerprint="gpu-uuid",
        model=variant,
        profile=profile,
        issued_at=now,
        valid_for=timedelta(hours=1),
        checks={"load": True, "generate": True},
    )

    assert receipt.is_valid_at(now + timedelta(minutes=59))
    assert not receipt.is_valid_at(now + timedelta(hours=1, seconds=1))
    assert receipt.failure_code is None


def test_unavailable_receipt_requires_failure_code() -> None:
    with pytest.raises(ValueError, match="failure_code"):
        CapabilityReceipt.create(
            node_id="node-a",
            state=CapabilityState.UNAVAILABLE,
            runtime_version="1.0",
            runtime_fingerprint="runtime",
            device_fingerprint="device",
            model=None,
            profile=None,
            checks={"import": True, "generate": False},
        )

    assert FailureCode.RUNTIME_ABI_MISMATCH.value == "runtime_abi_mismatch"
