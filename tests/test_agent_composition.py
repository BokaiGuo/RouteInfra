from __future__ import annotations

from datetime import timedelta

import pytest

from routeinfra.agent import AgentService, ColdLoadManager
from routeinfra.contracts import ExecutionPlan, ExecutionProfile, ModelVariant, utc_now
from routeinfra.control import PlanSigner, PlanVerificationError
from routeinfra.plugins import DeviceSnapshot


def _model() -> ModelVariant:
    return ModelVariant(
        variant_id="tiny",
        model_id="tiny",
        revision="rev",
        tokenizer_digest="tok",
        weight_digest="weights",
        architecture="qwen2",
        dtype="float32",
        model_group="chat",
    )


def _device() -> DeviceSnapshot:
    return DeviceSnapshot(
        device_id="cpu-0",
        vendor="generic",
        device_family="cpu",
        device_kind="cpu",
        runtime_version="python",
    )


def _signed_plan(device: DeviceSnapshot) -> ExecutionPlan:
    profile = ExecutionProfile(
        profile_id="fusion-cpu-composition",
        engine="fusion_infer",
        backend="torch",
        device_kind="cpu",
        composition_id="composition-1",
        component_bindings=(
            {
                "role": "engine",
                "plugin_id": "fusion_infer",
                "plugin_version": "0.1.0",
                "device_fingerprint": device.fingerprint,
            },
            {
                "role": "device_backend",
                "plugin_id": "cpu",
                "plugin_version": "0.1.0",
                "device_fingerprint": device.fingerprint,
            },
        ),
    )
    now = utc_now()
    return PlanSigner(b"s" * 32).sign(
        ExecutionPlan(
            plan_id="plan-1",
            request_id="request-1",
            node_id="node-1",
            agent_endpoint="http://agent",
            model=_model(),
            profile=profile,
            issued_at=now,
            expires_at=now + timedelta(minutes=1),
        )
    )


def test_agent_rechecks_composition_binding_against_current_device() -> None:
    device = _device()
    service = AgentService(
        node_id="node-1",
        signer=PlanSigner(b"s" * 32),
        lifecycle=ColdLoadManager(capacity_bytes=16),
        device_snapshot_provider=lambda: device,
    )
    plan = _signed_plan(device)

    result = service.execute(
        plan,
        {},
        load=lambda selected: "runtime",
        invoke=lambda runtime, payload: runtime,
    )

    assert result == "runtime"


def test_agent_rejects_composition_bound_to_another_device() -> None:
    planned_device = _device()
    current_device = DeviceSnapshot(
        device_id="cpu-1",
        vendor="generic",
        device_family="cpu",
        device_kind="cpu",
        runtime_version="python",
    )
    service = AgentService(
        node_id="node-1",
        signer=PlanSigner(b"s" * 32),
        lifecycle=ColdLoadManager(capacity_bytes=16),
        device_snapshot_provider=lambda: current_device,
    )

    with pytest.raises(PlanVerificationError, match="device fingerprint"):
        service.execute(
            _signed_plan(planned_device),
            {},
            load=lambda selected: "runtime",
            invoke=lambda runtime, payload: runtime,
        )
