from __future__ import annotations

from routeinfra.contracts import CapabilityState
from routeinfra.plugins import builtin_plugin_registry
from routeinfra.plugins.device import discover_device_capability, discover_device_snapshot


def test_device_discovery_returns_fingerprint_and_verified_probe_receipt() -> None:
    snapshot = discover_device_snapshot()
    receipt = discover_device_capability(snapshot)

    assert snapshot.fingerprint
    assert snapshot.to_dict()["fingerprint"] == snapshot.fingerprint
    assert receipt.device_fingerprint == snapshot.fingerprint
    assert receipt.state is CapabilityState.VERIFIED
    assert receipt.checks["device"]


def test_builtin_plugins_expose_the_external_component_roles() -> None:
    registry = builtin_plugin_registry()
    expected = {"vllm", "sglang", "lmcache", "flexkv", "mooncake", "fusion_infer"}
    assert expected.issubset({manifest.plugin_id for manifest in registry.manifests()})
    assert "kv_store" in {role.value for role in registry.get("lmcache").manifest.roles}
