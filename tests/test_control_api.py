from __future__ import annotations

from datetime import timedelta

from fastapi.testclient import TestClient

from routeinfra.agent import AgentService, ColdLoadManager
from routeinfra.api import create_agent_app, create_controller_app
from routeinfra.contracts import (
    CapabilityReceipt,
    CapabilityState,
    ExecutionPlan,
    ExecutionProfile,
    ModelVariant,
    QualityReceipt,
    utc_now,
)
from routeinfra.control import ControllerService, PlanSigner
from routeinfra.plugins import DeviceSnapshot
from routeinfra.routing.planner import RoutingCandidate
from routeinfra.store import SQLiteStateStore


def _candidate(now):
    model = ModelVariant(
        variant_id="tiny",
        model_id="tiny",
        revision="rev",
        tokenizer_digest="tok",
        weight_digest="weights",
        architecture="qwen2",
        dtype="float32",
        model_group="chat",
    )
    profile = ExecutionProfile(
        profile_id="fusion-cpu",
        engine="fusion_infer",
        backend="torch",
        device_kind="cpu",
        options={"memory_bytes": 4},
    )
    capability = CapabilityReceipt.create(
        node_id="node-a",
        state=CapabilityState.VERIFIED,
        runtime_version="0.1",
        runtime_fingerprint="fusion:0.1",
        device_fingerprint="cpu",
        model=model,
        profile=profile,
        checks={"load": True, "generate": True},
        metrics={
            "throughput_tps": 10,
            "ttft_ms": 5,
            "tpot_ms": 2,
            "latency_ms": 20,
            "memory_bytes": 4,
            "cost": 1,
        },
        issued_at=now,
        valid_for=timedelta(hours=1),
    )
    quality = QualityReceipt(
        receipt_id="quality-tiny",
        model_variant_id="tiny",
        benchmark="suite",
        score=0.9,
        metric="accuracy",
        dataset_digest="data",
        issued_at=now,
        expires_at=now + timedelta(hours=1),
        sample_count=10,
    )
    return RoutingCandidate(
        node_id="node-a",
        agent_endpoint="http://node-a:8081",
        model=model,
        profile=profile,
        capability=capability,
        quality_receipts=(quality,),
        loaded=True,
        free_memory_bytes=16,
    )


def test_controller_http_routes_without_receiving_raw_prompt(tmp_path) -> None:
    now = utc_now()
    service = ControllerService(
        store=SQLiteStateStore(tmp_path / "api.db"),
        signer=PlanSigner(b"s" * 32),
    )
    service.publish_candidate(_candidate(now))
    client = TestClient(create_controller_app(service))

    response = client.post(
        "/v1/route",
        json={
            "request_id": "req-1",
            "model_group": "chat",
            "prompt_sha256": "a" * 64,
            "input_tokens": 2,
            "output_tokens": 2,
            "allow_quality_tradeoff": True,
            "slo": {"min_quality": 0.8},
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["selected_plan"]["node_id"] == "node-a"
    assert "prompt" not in payload["request"]


def test_agent_http_verifies_plan_before_invoking_runtime() -> None:
    now = utc_now()
    signer = PlanSigner(b"s" * 32)
    candidate = _candidate(now)
    plan = signer.sign(
        ExecutionPlan(
            plan_id="plan-1",
            request_id="req-1",
            node_id="node-a",
            agent_endpoint="http://node-a:8081",
            model=candidate.model,
            profile=candidate.profile,
            issued_at=now,
            expires_at=now + timedelta(minutes=1),
            cold_start=True,
            lease_id="lease-1",
        )
    )
    service = AgentService(
        node_id="node-a",
        signer=signer,
        lifecycle=ColdLoadManager(capacity_bytes=16),
    )
    app = create_agent_app(
        service,
        load=lambda selected: {"model": selected.model.variant_id},
        invoke=lambda runtime, payload: {
            "model": runtime["model"],
            "choices": [{"message": {"content": payload["messages"][0]["content"]}}],
        },
    )
    client = TestClient(app)

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "tiny",
            "messages": [{"role": "user", "content": "hello"}],
            "route_plan": plan.to_dict(),
        },
    )

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "hello"


def test_controller_heartbeat_refreshes_device_fact_for_candidates(tmp_path) -> None:
    now = utc_now()
    service = ControllerService(
        store=SQLiteStateStore(tmp_path / "heartbeat.db"),
        signer=PlanSigner(b"s" * 32),
    )
    service.publish_candidate(_candidate(now))
    snapshot = DeviceSnapshot(
        device_id="cpu-0",
        vendor="generic",
        device_family="cpu",
        device_kind="cpu",
        runtime_version="python-refresh",
    )

    service.heartbeat(
        "node-a",
        "http://node-a:8081",
        free_memory_bytes=32,
        device_snapshot=snapshot,
    )

    refreshed = service.candidates(now)[0]
    assert refreshed.device_snapshot == snapshot
    assert refreshed.free_memory_bytes == 32
