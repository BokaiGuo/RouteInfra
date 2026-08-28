from __future__ import annotations

from datetime import timedelta

import pytest

from routeinfra.contracts import CapabilityReceipt, CapabilityState, ExecutionProfile, ModelVariant
from routeinfra.plugins import (
    ComponentBinding,
    ComponentRole,
    ComponentRoutePolicy,
    DeviceCapabilityReceipt,
    DeviceSnapshot,
    PluginProbeResult,
    PluginState,
    RoutePluginManifest,
)
from routeinfra.plugins.registry import PluginRegistry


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
        profile_id="vllm-lmcache-cuda",
        engine="vllm",
        backend="openai",
        device_kind="cuda",
        operator_set=("paged_attention",),
        composition_id="composition-1",
        component_bindings=(
            {"role": "engine", "plugin_id": "vllm"},
            {"role": "kv_store", "plugin_id": "lmcache"},
        ),
    )


def _device() -> DeviceSnapshot:
    return DeviceSnapshot(
        device_id="gpu-0",
        vendor="nvidia",
        device_family="blackwell",
        device_kind="cuda",
        driver_version="580.0",
        runtime_version="cuda-13.0",
        compute_capability="12.0",
        total_memory_bytes=16 * 1024**3,
        free_memory_bytes=12 * 1024**3,
        supported_dtypes=("float16", "bfloat16"),
        supported_kernels=("torch", "triton"),
        supported_collectives=("nccl",),
        topology={"numa": ["numa-0"], "nics": ["mlx5_0"]},
    )


def _capability(*, state: CapabilityState = CapabilityState.VERIFIED) -> CapabilityReceipt:
    device = _device()
    return CapabilityReceipt.create(
        node_id="node-1",
        state=state,
        runtime_version="vllm-0.17.2",
        runtime_fingerprint="runtime-1",
        device_fingerprint=device.fingerprint,
        model=_model(),
        profile=_profile(),
        checks={"load": True, "generate": True},
        valid_for=timedelta(hours=1),
    )


def test_device_snapshot_fingerprint_is_stable_and_serializable() -> None:
    device = _device()
    restored = DeviceSnapshot.from_dict(device.to_dict())
    assert restored.fingerprint == device.fingerprint
    assert restored.to_dict()["fingerprint"] == device.fingerprint


def test_manifest_rejects_empty_roles_and_binding_has_explicit_identity() -> None:
    with pytest.raises(ValueError, match="roles"):
        RoutePluginManifest(
            plugin_id="broken",
            version="0.1",
            license="Apache-2.0",
            source_repository="https://example.invalid/broken",
            roles=(),
        )

    binding = ComponentBinding(
        role=ComponentRole.KV_STORE,
        plugin_id="lmcache",
        plugin_version="0.1.0",
        model_identity=_model().identity,
        device_fingerprint=_device().fingerprint,
    )
    assert binding.to_dict()["role"] == "kv_store"
    assert binding.identity


def test_device_receipt_requires_device_bound_success() -> None:
    receipt = DeviceCapabilityReceipt.create(
        snapshot=_device(),
        state=CapabilityState.VERIFIED,
        checks={"probe": True, "topology": True},
        valid_for=timedelta(minutes=5),
    )
    assert receipt.is_valid_at()
    assert receipt.device_fingerprint == _device().fingerprint
    assert DeviceCapabilityReceipt.from_dict(receipt.to_dict()) == receipt


def test_manifest_round_trip_preserves_protocol_and_runtime_requirements() -> None:
    manifest = RoutePluginManifest(
        plugin_id="transport",
        version="1.0.0",
        license="Apache-2.0",
        source_repository="https://example.invalid/transport",
        roles=(ComponentRole.KV_TRANSPORT,),
        external_commands=("transportd", "--version"),
        abi_requirements=("cuda>=12",),
        driver_requirements=("nvidia>=550",),
        topology_requirements={"nics": ["rdma"]},
        requires_protocols=("kv_connector",),
        supported_runtime_versions=("cuda-13",),
        supported_kv_layouts=("paged-v1",),
    )
    restored = RoutePluginManifest.from_dict(manifest.to_dict())
    assert restored == manifest
    assert restored.fingerprint == manifest.fingerprint


def test_plugin_probe_result_distinguishes_executable_from_verified() -> None:
    result = PluginProbeResult(
        plugin_id="lmcache",
        version="0.1.0",
        state=PluginState.EXECUTABLE,
        checks={"import": True},
        detail="package is importable; model execution not verified",
    )
    assert result.state is PluginState.EXECUTABLE
    assert result.to_dict()["state"] == "executable"


def test_policy_defaults_to_fail_closed_for_experimental_plugins() -> None:
    policy = ComponentRoutePolicy()
    assert not policy.allow_experimental
    assert policy.allows_plugin("vllm")
    assert not ComponentRoutePolicy(denied_plugins=("vllm",)).allows_plugin("vllm")


def test_entry_point_discovery_registers_plugin_without_promoting_probe_state(monkeypatch) -> None:
    manifest = RoutePluginManifest(
        plugin_id="test-plugin",
        version="1.0.0",
        license="Apache-2.0",
        source_repository="https://example.invalid/test-plugin",
        roles=(ComponentRole.KERNEL_PROVIDER,),
    )

    plugin_manifest = manifest

    class Plugin:
        manifest = plugin_manifest

        def probe(self, device):
            return PluginProbeResult(
                plugin_id="test-plugin",
                version="1.0.0",
                state=PluginState.EXECUTABLE,
                checks={"import": True},
            )

    class EntryPoint:
        name = "test-plugin"

        def load(self):
            return Plugin()

    class EntryPoints:
        def select(self, *, group):
            assert group == "routeinfra.plugins"
            return [EntryPoint()]

    import routeinfra.plugins.registry as registry_module

    monkeypatch.setattr(registry_module.metadata, "entry_points", lambda: EntryPoints())
    registry = PluginRegistry()
    loaded = registry.discover()
    assert loaded == ("test-plugin",)
    assert registry.get("test-plugin").manifest == manifest
    assert registry.get("test-plugin").probe(_device()).state is PluginState.EXECUTABLE
