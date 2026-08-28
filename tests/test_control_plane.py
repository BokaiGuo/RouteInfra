from __future__ import annotations

import threading
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from routeinfra.agent import ColdLoadManager, InstanceState
from routeinfra.contracts import (
    CapabilityReceipt,
    CapabilityState,
    ExecutionPlan,
    ExecutionProfile,
    ModelVariant,
    QualityReceipt,
    RouteRequest,
    SLOConstraints,
)
from routeinfra.control import ControllerService, PlanSigner, PlanVerificationError
from routeinfra.routing.planner import RoutingCandidate
from routeinfra.sdk import RouteInfraClient
from routeinfra.store import SQLiteStateStore


NOW = datetime(2026, 8, 27, 3, 0, tzinfo=timezone.utc)


def _variant() -> ModelVariant:
    return ModelVariant(
        variant_id="qwen",
        model_id="qwen",
        revision="rev",
        tokenizer_digest="tok",
        weight_digest="weights",
        architecture="qwen2",
        dtype="bfloat16",
        model_group="chat",
    )


def _profile() -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="fusion-cuda",
        engine="fusion_infer",
        backend="torch",
        device_kind="cuda",
        options={"memory_bytes": 4},
    )


def _plan() -> ExecutionPlan:
    return ExecutionPlan(
        plan_id="plan-1",
        request_id="req-1",
        node_id="node-a",
        agent_endpoint="http://node-a:8081",
        model=_variant(),
        profile=_profile(),
        issued_at=NOW,
        expires_at=NOW + timedelta(seconds=30),
        cold_start=True,
        lease_id="lease-1",
    )


def _candidate() -> RoutingCandidate:
    model = _variant()
    profile = _profile()
    capability = CapabilityReceipt.create(
        node_id="node-a",
        state=CapabilityState.VERIFIED,
        runtime_version="0.1.0",
        runtime_fingerprint="fusion:0.1.0",
        device_fingerprint="gpu-a",
        model=model,
        profile=profile,
        checks={"load": True, "generate": True},
        metrics={
            "throughput_tps": 100,
            "ttft_ms": 20,
            "tpot_ms": 5,
            "latency_ms": 100,
            "memory_bytes": 4,
            "cost": 1,
            "cold_start_ms": 10,
        },
        issued_at=NOW,
        valid_for=timedelta(hours=1),
    )
    quality = QualityReceipt(
        receipt_id="quality-qwen",
        model_variant_id="qwen",
        benchmark="suite",
        score=0.9,
        metric="accuracy",
        dataset_digest="dataset",
        issued_at=NOW,
        expires_at=NOW + timedelta(days=1),
        sample_count=100,
    )
    return RoutingCandidate(
        node_id="node-a",
        agent_endpoint="http://node-a:8081",
        model=model,
        profile=profile,
        capability=capability,
        quality_receipts=(quality,),
        loaded=False,
        free_memory_bytes=16,
    )


def test_plan_signer_rejects_tampering_and_expiration() -> None:
    signer = PlanSigner(b"x" * 32)
    signed = signer.sign(_plan())

    signer.verify(signed, expected_node_id="node-a", now=NOW)
    with pytest.raises(PlanVerificationError, match="signature"):
        signer.verify(replace(signed, node_id="node-b"), expected_node_id="node-b", now=NOW)
    with pytest.raises(PlanVerificationError, match="expired"):
        signer.verify(signed, expected_node_id="node-a", now=NOW + timedelta(minutes=1))


def test_cold_load_manager_single_flights_concurrent_loads() -> None:
    manager = ColdLoadManager(capacity_bytes=16)
    calls = 0
    calls_lock = threading.Lock()

    def load(plan):
        nonlocal calls
        with calls_lock:
            calls += 1
        time.sleep(0.05)
        return {"runtime": plan.profile.engine}

    errors = []

    def worker():
        try:
            manager.ensure_loaded(_plan(), load, timeout_s=1.0)
        except Exception as exc:  # pragma: no cover - asserted through errors
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors
    assert calls == 1
    assert manager.get(_plan()).state is InstanceState.READY


def test_controller_signs_selected_agent_plan_and_persists_receipt(tmp_path) -> None:
    store = SQLiteStateStore(tmp_path / "control.db")
    controller = ControllerService(store=store, signer=PlanSigner(b"s" * 32))
    controller.publish_candidate(_candidate())
    request = RouteRequest(
        request_id="req-1",
        model_group="chat",
        prompt="private",
        input_tokens=8,
        output_tokens=4,
        allow_quality_tradeoff=True,
        slo=SLOConstraints(max_ttft_ms=100, min_quality=0.8),
    )

    receipt = controller.route(request, now=NOW)

    assert receipt.selected_plan.signature
    assert receipt.selected_plan.lease_id
    controller.signer.verify(receipt.selected_plan, expected_node_id="node-a", now=NOW)


def test_sdk_routes_then_calls_agent_directly() -> None:
    calls = []
    plan = PlanSigner(b"s" * 32).sign(_plan())

    class FakeTransport:
        def post_json(self, url, payload, headers=None):
            calls.append((url, payload))
            if url.endswith("/v1/route"):
                return {"selected_plan": plan.to_dict(), "receipt_id": "route-1"}
            return {"choices": [{"message": {"content": "ok"}}]}

    client = RouteInfraClient("http://controller:8080", transport=FakeTransport())
    response = client.chat(
        RouteRequest(
            request_id="req-1",
            model_group="chat",
            prompt="hello",
            input_tokens=1,
            output_tokens=2,
        )
    )

    assert response["choices"][0]["message"]["content"] == "ok"
    assert calls[0][0] == "http://controller:8080/v1/route"
    assert calls[1][0] == "http://node-a:8081/v1/chat/completions"
    assert calls[1][1]["route_plan"]["signature"] == plan.signature
