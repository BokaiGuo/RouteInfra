from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from routeinfra.contracts import (
    CapabilityReceipt,
    CapabilityState,
    ExecutionProfile,
    FailureCode,
    ModelVariant,
    QualityReceipt,
    RouteRequest,
    SLOConstraints,
)
from routeinfra.routing.planner import EvidenceRouter, NoFeasiblePlan, RoutingCandidate


NOW = datetime(2026, 8, 27, 3, 0, tzinfo=timezone.utc)


def _variant(name: str) -> ModelVariant:
    return ModelVariant(
        variant_id=name,
        model_id=name,
        revision="rev-1",
        tokenizer_digest="tok",
        weight_digest=f"weights-{name}",
        architecture="qwen2",
        dtype="bfloat16",
        model_group="chat",
    )


def _candidate(
    name: str,
    *,
    engine: str,
    throughput: float,
    ttft: float,
    loaded: bool = True,
    quality: float | None = 0.9,
    valid_for: timedelta = timedelta(hours=1),
) -> RoutingCandidate:
    model = _variant(name)
    profile = ExecutionProfile(
        profile_id=f"{engine}-{name}",
        engine=engine,
        backend="cuda",
        device_kind="cuda",
    )
    capability = CapabilityReceipt.create(
        node_id="node-a",
        state=CapabilityState.VERIFIED,
        runtime_version="1.0",
        runtime_fingerprint=f"{engine}:1.0",
        device_fingerprint="gpu-a",
        model=model,
        profile=profile,
        checks={"load": True, "generate": True},
        metrics={
            "throughput_tps": throughput,
            "ttft_ms": ttft,
            "tpot_ms": 5.0,
            "latency_ms": ttft + 50.0,
            "memory_bytes": 4_000_000_000,
            "cost": 1.0,
            "cold_start_ms": 500.0,
        },
        issued_at=NOW,
        valid_for=valid_for,
    )
    qualities = ()
    if quality is not None:
        qualities = (
            QualityReceipt(
                receipt_id=f"quality-{name}",
                model_variant_id=name,
                benchmark="quality-suite",
                score=quality,
                metric="normalized_accuracy",
                dataset_digest="dataset",
                issued_at=NOW,
                expires_at=NOW + timedelta(days=7),
                sample_count=100,
            ),
        )
    return RoutingCandidate(
        node_id="node-a",
        agent_endpoint="http://node-a:8081",
        model=model,
        profile=profile,
        capability=capability,
        quality_receipts=qualities,
        loaded=loaded,
        free_memory_bytes=12_000_000_000,
    )


def _request(**kwargs) -> RouteRequest:
    return RouteRequest(
        request_id="req-1",
        model_group="chat",
        prompt="private",
        input_tokens=32,
        output_tokens=16,
        slo=SLOConstraints(max_ttft_ms=400.0, min_quality=0.8),
        **kwargs,
    )


def test_router_rejects_expired_capability_receipt() -> None:
    candidate = _candidate(
        "expired",
        engine="vllm",
        throughput=100,
        ttft=20,
        valid_for=timedelta(seconds=1),
    )

    with pytest.raises(NoFeasiblePlan) as caught:
        EvidenceRouter().route(_request(), [candidate], now=NOW + timedelta(seconds=2))

    assert caught.value.receipt.candidates[0].rejection_codes == (FailureCode.CAPABILITY_EXPIRED,)


def test_router_requires_quality_evidence_for_cross_model_routing() -> None:
    verified = _candidate("strong", engine="vllm", throughput=80, ttft=40, quality=0.95)
    missing = _candidate("weak", engine="sglang", throughput=200, ttft=20, quality=None)

    receipt = EvidenceRouter().route(_request(allow_quality_tradeoff=True), [verified, missing], now=NOW)

    assert receipt.selected_plan is not None
    assert receipt.selected_plan.model.variant_id == "strong"
    rejected = next(item for item in receipt.candidates if item.model_variant_id == "weak")
    assert FailureCode.QUALITY_UNVERIFIED in rejected.rejection_codes


def test_router_applies_cold_start_cost_before_pareto_selection() -> None:
    warm = _candidate("warm", engine="ollama", throughput=60, ttft=100, loaded=True)
    cold = _candidate("cold", engine="vllm", throughput=200, ttft=20, loaded=False)

    receipt = EvidenceRouter().route(_request(allow_quality_tradeoff=True), [warm, cold], now=NOW)

    assert receipt.selected_plan is not None
    assert receipt.selected_plan.model.variant_id == "warm"
    cold_assessment = next(item for item in receipt.candidates if item.model_variant_id == "cold")
    assert FailureCode.SLO_UNSATISFIABLE in cold_assessment.rejection_codes


def test_shadow_bandit_never_changes_production_plan() -> None:
    fast = _candidate("fast", engine="vllm", throughput=200, ttft=20)
    slow = _candidate("slow", engine="sglang", throughput=50, ttft=30)

    class PreferSlowShadow:
        def choose(self, candidates, request):
            return next(item for item in candidates if item.model.variant_id == "slow")

    receipt = EvidenceRouter(shadow_policy=PreferSlowShadow()).route(
        _request(allow_quality_tradeoff=True),
        [fast, slow],
        now=NOW,
    )

    assert receipt.selected_plan is not None
    assert receipt.selected_plan.model.variant_id == "fast"
    assert receipt.shadow_plan["model_variant_id"] == "slow"
