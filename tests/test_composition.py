from __future__ import annotations

from datetime import timedelta

import pytest

from routeinfra.composition import CompositionCompiler, PluginCandidate, discover_plugin_candidates
from routeinfra.contracts import CapabilityReceipt, CapabilityState, ExecutionProfile, ModelVariant, RouteRequest
from routeinfra.plugins import (
    ComponentRole,
    ComponentRoutePolicy,
    DeviceCapabilityReceipt,
    DeviceSnapshot,
    PluginProbeResult,
    PluginState,
    RoutePluginManifest,
)
from routeinfra.routing.planner import EvidenceRouter, NoFeasiblePlan, RoutingCandidate


def _model() -> ModelVariant:
    return ModelVariant(
        variant_id="tiny-qwen",
        model_id="tiny/qwen",
        revision="rev-1",
        tokenizer_digest="tok-1",
        weight_digest="weights-1",
        architecture="qwen2",
        dtype="float16",
        model_group="chat",
    )


def _profile() -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="vllm-cuda",
        engine="vllm",
        backend="openai",
        device_kind="cuda",
        kv_layout_fingerprint="paged-v1",
    )


def _device() -> DeviceSnapshot:
    return DeviceSnapshot(
        device_id="gpu-0",
        vendor="nvidia",
        device_family="blackwell",
        device_kind="cuda",
        driver_version="580",
        runtime_version="cuda-13",
        total_memory_bytes=16 * 1024**3,
        free_memory_bytes=12 * 1024**3,
    )


def _candidate(
    plugin_id: str,
    roles: tuple[ComponentRole, ...],
    *,
    state: PluginState = PluginState.VERIFIED,
    provides: tuple[str, ...] = (),
    requires: tuple[str, ...] = (),
    supported_devices: tuple[str, ...] = ("cuda",),
) -> PluginCandidate:
    manifest = RoutePluginManifest(
        plugin_id=plugin_id,
        version="1.0.0",
        license="Apache-2.0",
        source_repository=f"https://example.invalid/{plugin_id}",
        roles=roles,
        provides_protocols=provides,
        requires_protocols=requires,
        supported_devices=supported_devices,
        supported_runtimes=("vllm",),
        supported_architectures=("qwen2",),
        supported_dtypes=("float16",),
    )
    device = _device()
    capability = CapabilityReceipt.create(
        node_id="node-1",
        state=CapabilityState.VERIFIED if state is PluginState.VERIFIED else CapabilityState.EXPERIMENTAL,
        runtime_version="vllm-1",
        runtime_fingerprint="runtime-1",
        device_fingerprint=device.fingerprint,
        model=_model(),
        profile=_profile(),
        checks={"load": True, "generate": True},
        valid_for=timedelta(hours=1),
    )
    return PluginCandidate(
        manifest=manifest,
        probe=PluginProbeResult(
            plugin_id=plugin_id,
            version="1.0.0",
            state=state,
            checks={"probe": True},
        ),
        capability=capability,
    )


def _device_receipt() -> DeviceCapabilityReceipt:
    return DeviceCapabilityReceipt.create(
        snapshot=_device(),
        state=CapabilityState.VERIFIED,
        checks={"probe": True, "topology": True},
        valid_for=timedelta(hours=1),
    )


def test_compiler_builds_role_graph_and_embeds_bindings_in_profile() -> None:
    candidates = [
        _candidate("vllm", (ComponentRole.ENGINE, ComponentRole.SCHEDULER), provides=("openai",)),
        _candidate("lmcache", (ComponentRole.KV_STORE,), requires=("openai",), provides=("kv_connector",)),
        _candidate("torch", (ComponentRole.KERNEL_PROVIDER,), provides=("kernel",)),
        _candidate("cuda", (ComponentRole.DEVICE_BACKEND,), provides=("cuda",)),
    ]

    results = CompositionCompiler().compile(
        model=_model(),
        profile=_profile(),
        device=_device(),
        device_receipt=_device_receipt(),
        candidates=candidates,
        required_roles=(ComponentRole.ENGINE, ComponentRole.DEVICE_BACKEND),
    )

    verified = [item for item in results if item.receipt.state is CapabilityState.VERIFIED]
    assert verified
    composition = next(
        item.composition
        for item in verified
        if item.composition is not None
        and item.composition.binding(ComponentRole.KV_STORE) is not None
        and item.composition.binding(ComponentRole.KERNEL_PROVIDER) is not None
    )
    assert composition is not None
    assert composition.binding(ComponentRole.ENGINE).plugin_id == "vllm"
    assert composition.binding(ComponentRole.KV_STORE).plugin_id == "lmcache"
    assert composition.to_profile().composition_id == composition.composition_id
    assert composition.to_profile().options["routeinfra_composition_id"] == composition.composition_id
    assert {item["plugin_id"] for item in composition.to_profile().component_bindings} == {
        "vllm", "lmcache", "torch", "cuda"
    }


def test_compiler_rejects_protocol_mismatch_and_missing_composition_evidence() -> None:
    results = CompositionCompiler().compile(
        model=_model(),
        profile=_profile(),
        device=_device(),
        device_receipt=_device_receipt(),
        candidates=[
            _candidate("vllm", (ComponentRole.ENGINE,), provides=("openai",)),
            _candidate("bad-kv", (ComponentRole.KV_STORE,), requires=("other_protocol",)),
            _candidate("cuda", (ComponentRole.DEVICE_BACKEND,), provides=("cuda",)),
        ],
        required_roles=(ComponentRole.ENGINE, ComponentRole.KV_STORE, ComponentRole.DEVICE_BACKEND),
    )

    assert results
    assert all(item.composition is None for item in results)
    assert any("protocol" in item.receipt.failure_detail for item in results)


def test_compiler_does_not_promote_experimental_plugin_without_policy() -> None:
    candidates = [
        _candidate("vllm", (ComponentRole.ENGINE,), state=PluginState.EXPERIMENTAL),
        _candidate("cuda", (ComponentRole.DEVICE_BACKEND,), provides=("cuda",)),
    ]

    blocked = CompositionCompiler().compile(
        model=_model(), profile=_profile(), device=_device(), device_receipt=_device_receipt(),
        candidates=candidates,
        required_roles=(ComponentRole.ENGINE, ComponentRole.DEVICE_BACKEND),
    )
    allowed = CompositionCompiler().compile(
        model=_model(), profile=_profile(), device=_device(), device_receipt=_device_receipt(),
        candidates=candidates,
        policy=ComponentRoutePolicy(allow_experimental=True),
        required_roles=(ComponentRole.ENGINE, ComponentRole.DEVICE_BACKEND),
    )
    assert all(item.receipt.state is not CapabilityState.VERIFIED for item in blocked)
    assert any(item.receipt.state is CapabilityState.EXPERIMENTAL for item in allowed)


def test_evidence_router_signs_bound_composition_profile_and_records_candidates() -> None:
    candidates = [
        _candidate("vllm", (ComponentRole.ENGINE, ComponentRole.SCHEDULER), provides=("openai",)),
        _candidate("cuda", (ComponentRole.DEVICE_BACKEND,), provides=("cuda",)),
    ]
    compiled = next(
        item for item in CompositionCompiler().compile(
            model=_model(), profile=_profile(), device=_device(), device_receipt=_device_receipt(),
            candidates=candidates,
            required_roles=(ComponentRole.ENGINE, ComponentRole.DEVICE_BACKEND),
        )
        if item.receipt.state is CapabilityState.VERIFIED and item.composition is not None
    )
    composition = compiled.composition
    assert composition is not None
    routing_candidate = RoutingCandidate(
        node_id="node-1",
        agent_endpoint="http://agent-1",
        model=_model(),
        profile=_profile(),
        capability=_capability_for_router(),
        loaded=True,
        composition=composition,
        composition_receipt=compiled.receipt,
    )

    receipt = EvidenceRouter().route(
        RouteRequest(
            request_id="request-1",
            model_group="chat",
            prompt="hello",
            input_tokens=1,
            output_tokens=2,
        ),
        [routing_candidate],
    )

    assert receipt.selected_plan is not None
    assert receipt.selected_plan.profile.composition_id == composition.composition_id
    assert receipt.selected_plan.profile.component_bindings
    assert receipt.composition_candidates[0]["composition_receipt"]["state"] == "verified"


def test_plugin_candidate_discovery_keeps_probe_and_execution_evidence_separate() -> None:
    registry_candidates = []
    for candidate in (
        _candidate("vllm", (ComponentRole.ENGINE,), provides=("openai",)),
        _candidate("cuda", (ComponentRole.DEVICE_BACKEND,), provides=("cuda",)),
    ):
        class Plugin:
            manifest = candidate.manifest

            def probe(self, device):
                return candidate.probe

        registry_candidates.append(Plugin())

    class Registry:
        def values(self):
            return registry_candidates

    discovered = discover_plugin_candidates(Registry(), _device())
    assert len(discovered) == 2
    assert all(item.capability is None for item in discovered)
    assert {item.probe.state for item in discovered} == {PluginState.VERIFIED}


def test_router_rejects_composition_without_its_own_receipt() -> None:
    candidates = [
        _candidate("vllm", (ComponentRole.ENGINE,), provides=("openai",)),
        _candidate("cuda", (ComponentRole.DEVICE_BACKEND,), provides=("cuda",)),
    ]
    compiled = next(
        item for item in CompositionCompiler().compile(
            model=_model(), profile=_profile(), device=_device(), device_receipt=_device_receipt(),
            candidates=candidates,
            required_roles=(ComponentRole.ENGINE, ComponentRole.DEVICE_BACKEND),
        )
        if item.composition is not None
    )
    composition = compiled.composition
    assert composition is not None
    routing_candidate = RoutingCandidate(
        node_id="node-1",
        agent_endpoint="http://agent-1",
        model=_model(),
        profile=_profile(),
        capability=_capability_for_router(),
        loaded=True,
        composition=composition,
    )

    with pytest.raises(NoFeasiblePlan) as caught:
        EvidenceRouter().route(
            RouteRequest(
                request_id="request-no-composition-receipt",
                model_group="chat",
                prompt="hello",
                input_tokens=1,
                output_tokens=2,
            ),
            [routing_candidate],
        )
    assert caught.value.receipt.candidates[0].rejection_codes


def test_router_rejects_capability_when_heartbeat_device_fact_changed() -> None:
    candidate = RoutingCandidate(
        node_id="node-1",
        agent_endpoint="http://agent-1",
        model=_model(),
        profile=_profile(),
        capability=_capability_for_router(),
        loaded=True,
        device_snapshot=DeviceSnapshot(
            device_id="gpu-1",
            vendor="nvidia",
            device_family="different-gpu",
            device_kind="cuda",
            runtime_version="cuda-13",
        ),
    )

    with pytest.raises(NoFeasiblePlan) as caught:
        EvidenceRouter().route(
            RouteRequest(
                request_id="request-stale-device",
                model_group="chat",
                prompt="hello",
                input_tokens=1,
                output_tokens=2,
            ),
            [candidate],
        )
    assert "device_unsupported" in {
        code.value for code in caught.value.receipt.candidates[0].rejection_codes
    }


def _capability_for_router() -> CapabilityReceipt:
    device = _device()
    return CapabilityReceipt.create(
        node_id="node-1",
        state=CapabilityState.VERIFIED,
        runtime_version="vllm-1",
        runtime_fingerprint="runtime-1",
        device_fingerprint=device.fingerprint,
        model=_model(),
        profile=_profile(),
        checks={"load": True, "generate": True},
        metrics={"ttft_ms": 10.0, "tpot_ms": 1.0, "latency_ms": 20.0, "memory_bytes": 1.0, "throughput_tps": 10.0, "cost": 1.0},
        valid_for=timedelta(hours=1),
    )
