# SPDX-License-Identifier: Apache-2.0
"""RouteInfra plugin contracts and discovery."""

from routeinfra.contracts import CapabilityState

from .types import (
    ComponentBinding,
    ComponentRole,
    ComponentRoutePolicy,
    CompositionReceipt,
    DeviceCapabilityReceipt,
    DeviceSnapshot,
    ExecutionComposition,
    PluginProbeResult,
    PluginState,
    RoutePluginManifest,
)
from .builtin import BuiltinPlugin, PluginLifecycleError, builtin_plugin_registry, builtin_plugins
from .device import discover_device_capability, discover_device_snapshot
from .registry import PLUGIN_ENTRY_POINT_GROUP, PluginProbe, PluginRegistry, RouteInfraPlugin
from .verification import PluginCapabilityVerifier
from .connectors import OfficialConnectorPlugin, flexkv_connector_factory, flexkv_connector_plugin

__all__ = [
    "ComponentBinding",
    "CapabilityState",
    "ComponentRole",
    "ComponentRoutePolicy",
    "CompositionReceipt",
    "DeviceCapabilityReceipt",
    "DeviceSnapshot",
    "ExecutionComposition",
    "PluginProbeResult",
    "PluginState",
    "RoutePluginManifest",
    "BuiltinPlugin",
    "PluginLifecycleError",
    "builtin_plugin_registry",
    "builtin_plugins",
    "PLUGIN_ENTRY_POINT_GROUP",
    "PluginRegistry",
    "PluginProbe",
    "PluginCapabilityVerifier",
    "OfficialConnectorPlugin",
    "flexkv_connector_factory",
    "flexkv_connector_plugin",
    "RouteInfraPlugin",
    "discover_device_capability",
    "discover_device_snapshot",
]
