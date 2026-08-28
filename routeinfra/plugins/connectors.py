# SPDX-License-Identifier: Apache-2.0
"""Adapters for upstream KV and transport connectors.

The wrapper keeps upstream APIs outside RouteInfra while giving the Agent a
stable lifecycle boundary. A connector factory is intentionally explicit: an
unconfigured connector can be discovered, but it cannot be loaded by accident.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

from routeinfra.contracts import ExecutionProfile, FailureCode, ModelVariant

from .builtin import BuiltinPlugin, PluginLifecycleError
from .types import DeviceSnapshot, PluginProbeResult, PluginState, RoutePluginManifest


ConnectorFactory = Callable[[ModelVariant, ExecutionProfile, DeviceSnapshot], Any]


@dataclass(frozen=True)
class OfficialConnectorPlugin:
    """Expose an upstream connector through the RouteInfra plugin contract."""

    base: BuiltinPlugin
    connector_factory: Optional[ConnectorFactory] = None

    @property
    def manifest(self) -> RoutePluginManifest:
        return self.base.manifest

    def capabilities(self) -> RoutePluginManifest:
        return self.manifest

    def probe(self, device: DeviceSnapshot | None = None) -> PluginProbeResult:
        return self.base.probe(device)

    def health_check(self, device: DeviceSnapshot | None = None) -> PluginProbeResult:
        return self.base.health_check(device)

    def load(
        self,
        *,
        model: ModelVariant,
        profile: ExecutionProfile,
        device: DeviceSnapshot,
    ) -> Any:
        if self.connector_factory is None:
            raise PluginLifecycleError(
                FailureCode.CAPABILITY_UNVERIFIED,
                f"connector {self.manifest.plugin_id!r} has no configured upstream factory",
            )
        if not self.manifest.supports(device=device, model=model, profile=profile):
            raise PluginLifecycleError(
                FailureCode.DEVICE_UNSUPPORTED,
                f"connector {self.manifest.plugin_id!r} does not support this model/profile/device",
            )
        probe = self.probe(device)
        if probe.state is PluginState.UNAVAILABLE:
            raise PluginLifecycleError(
                probe.failure_code or FailureCode.RUNTIME_UNHEALTHY,
                probe.detail or f"connector {self.manifest.plugin_id!r} is unavailable",
            )
        try:
            return self.connector_factory(model, profile, device)
        except PluginLifecycleError:
            raise
        except Exception as exc:
            raise PluginLifecycleError(
                FailureCode.RUNTIME_UNHEALTHY,
                f"connector {self.manifest.plugin_id!r} failed to initialize: "
                f"{type(exc).__name__}: {exc}",
            ) from exc

    def unload(self, runtime: Any) -> None:
        self.base.unload(runtime)


def flexkv_connector_factory(
    model: ModelVariant,
    profile: ExecutionProfile,
    device: DeviceSnapshot,
) -> Any:
    """Create a real FlexKV client using the existing RouteInfra KV adapter.

    ``RemoteKVAdapter`` rejects missing layout data and this factory additionally
    rejects its stub state. That keeps a configured remote endpoint from being
    silently replaced by a local cache during capability verification.
    """
    del model, device
    options = profile.options
    endpoint = str(options.get("flexkv_endpoint") or options.get("remote_kv_endpoint") or "")
    model_config = options.get("flexkv_model_config") or options.get("remote_kv_model_config")
    if not endpoint:
        raise PluginLifecycleError(
            FailureCode.RUNTIME_NOT_INSTALLED,
            "FlexKV connector requires flexkv_endpoint or remote_kv_endpoint",
        )
    if not model_config:
        raise PluginLifecycleError(
            FailureCode.KV_LAYOUT_INCOMPATIBLE,
            "FlexKV connector requires flexkv_model_config or remote_kv_model_config",
        )
    from routeinfra.fusion_infer.kv_controller.remote_kv import RemoteKVAdapter

    adapter = RemoteKVAdapter(
        endpoint=endpoint,
        stub_mode=False,
        model_config=model_config,
        dp_client_id=int(options.get("dp_client_id") or 0),
    )
    if adapter.stub_mode:
        raise PluginLifecycleError(
            FailureCode.RUNTIME_UNHEALTHY,
            f"FlexKV endpoint did not produce a live connector: {endpoint}",
        )
    return adapter


def flexkv_connector_plugin(base: BuiltinPlugin) -> OfficialConnectorPlugin:
    """Wrap the built-in FlexKV manifest with its real connector factory."""
    if base.manifest.plugin_id != "flexkv":
        raise ValueError("flexkv_connector_plugin requires the flexkv manifest")
    return OfficialConnectorPlugin(base=base, connector_factory=flexkv_connector_factory)
