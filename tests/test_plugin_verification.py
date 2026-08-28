from __future__ import annotations

from datetime import timedelta

from routeinfra.contracts import CapabilityState, ExecutionProfile, ModelVariant
from routeinfra.plugins import (
    BuiltinPlugin,
    ComponentRole,
    DeviceSnapshot,
    OfficialConnectorPlugin,
    PluginProbeResult,
    PluginState,
    RoutePluginManifest,
)
from routeinfra.plugins.verification import PluginCapabilityVerifier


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
        profile_id="test-plugin-cpu",
        engine="test-engine",
        backend="test",
        device_kind="cpu",
    )


def _device() -> DeviceSnapshot:
    return DeviceSnapshot(
        device_id="cpu-0",
        vendor="generic",
        device_family="cpu",
        device_kind="cpu",
    )


def _manifest() -> RoutePluginManifest:
    return RoutePluginManifest(
        plugin_id="test-engine",
        version="1.0.0",
        license="Apache-2.0",
        source_repository="https://example.invalid/test-engine",
        roles=(ComponentRole.ENGINE,),
        supported_devices=("cpu",),
        supported_runtimes=("test-engine",),
        supported_architectures=("qwen2",),
        supported_dtypes=("float32",),
    )


class _Plugin:
    manifest = _manifest()

    def __init__(self, state: PluginState = PluginState.EXECUTABLE) -> None:
        self.state = state
        self.unloaded = False

    def probe(self, device):
        return PluginProbeResult(
            plugin_id=self.manifest.plugin_id,
            version=self.manifest.version,
            state=self.state,
            checks={"probe": self.state is not PluginState.UNAVAILABLE},
            failure_code=None,
        )

    def load(self, *, model, profile, device):
        assert model == _model()
        assert profile == _profile()
        assert device.fingerprint == _device().fingerprint
        return {"loaded": True}

    def unload(self, runtime):
        self.unloaded = True


def test_plugin_verifier_runs_exact_lifecycle_and_returns_verified_receipt() -> None:
    plugin = _Plugin()
    receipt = PluginCapabilityVerifier(valid_for=timedelta(minutes=5)).verify(
        plugin=plugin,
        node_id="node-1",
        runtime_version="test-engine-1",
        runtime_fingerprint="runtime-1",
        device=_device(),
        model=_model(),
        profile=_profile(),
        generate=lambda runtime: {"throughput_tps": 10.0},
    )

    assert receipt.state is CapabilityState.VERIFIED
    assert receipt.checks == {"load": True, "generate": True}
    assert receipt.metrics["throughput_tps"] == 10.0
    assert plugin.unloaded
    promoted = PluginCapabilityVerifier.promote_probe(plugin, receipt)
    assert promoted.state is PluginState.VERIFIED


def test_plugin_verifier_preserves_probe_failure_without_loading() -> None:
    plugin = _Plugin(PluginState.UNAVAILABLE)
    receipt = PluginCapabilityVerifier().verify(
        plugin=plugin,
        node_id="node-1",
        runtime_version="test-engine-1",
        runtime_fingerprint="runtime-1",
        device=_device(),
        model=_model(),
        profile=_profile(),
        generate=lambda runtime: {},
    )

    assert receipt.state is CapabilityState.UNAVAILABLE
    assert receipt.failure_code is not None
    assert not receipt.checks["load"]
    assert not plugin.unloaded


def test_official_connector_wrapper_uses_explicit_factory() -> None:
    runtime = {"connector": "fake-upstream"}
    plugin = OfficialConnectorPlugin(
        base=BuiltinPlugin(_manifest()),
        connector_factory=lambda model, profile, device: runtime,
    )

    assert plugin.load(model=_model(), profile=_profile(), device=_device()) is runtime
    plugin.unload(runtime)
