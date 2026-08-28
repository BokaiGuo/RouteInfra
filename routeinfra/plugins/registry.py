# SPDX-License-Identifier: Apache-2.0
"""Entry-point and in-process discovery for RouteInfra plugins."""

from __future__ import annotations

from importlib import metadata
from typing import Any, Protocol

from routeinfra.contracts import ExecutionProfile, ModelVariant

from .types import DeviceSnapshot, PluginProbeResult, RoutePluginManifest

PLUGIN_ENTRY_POINT_GROUP = "routeinfra.plugins"


class PluginProbe(Protocol):
    """Minimum discovery contract implemented by every RouteInfra plugin."""

    manifest: RoutePluginManifest

    def probe(self, device: DeviceSnapshot | None = None) -> PluginProbeResult:
        ...


class RouteInfraPlugin(PluginProbe, Protocol):
    """Lifecycle contract for a composable RouteInfra component."""

    def health_check(self, device: DeviceSnapshot | None = None) -> PluginProbeResult:
        ...

    def capabilities(self) -> RoutePluginManifest:
        ...

    def load(
        self,
        *,
        model: ModelVariant,
        profile: ExecutionProfile,
        device: DeviceSnapshot,
    ) -> Any:
        ...

    def unload(self, runtime: Any) -> None:
        ...


class PluginRegistry:
    def __init__(self) -> None:
        self._plugins: dict[str, RouteInfraPlugin] = {}
        self._discovery_errors: dict[str, str] = {}

    def register(self, plugin: RouteInfraPlugin, *, replace: bool = False) -> None:
        plugin_id = plugin.manifest.plugin_id.lower()
        if plugin_id in self._plugins and not replace:
            raise ValueError(f"RouteInfra plugin '{plugin.manifest.plugin_id}' is already registered")
        self._plugins[plugin_id] = plugin

    def get(self, plugin_id: str) -> RouteInfraPlugin:
        try:
            return self._plugins[plugin_id.lower()]
        except KeyError as exc:
            raise KeyError(f"RouteInfra plugin '{plugin_id}' was not found") from exc

    def has(self, plugin_id: str) -> bool:
        return plugin_id.lower() in self._plugins

    def values(self) -> tuple[RouteInfraPlugin, ...]:
        return tuple(self._plugins[key] for key in sorted(self._plugins))

    def manifests(self) -> tuple[RoutePluginManifest, ...]:
        return tuple(plugin.manifest for plugin in self.values())

    @property
    def discovery_errors(self) -> dict[str, str]:
        return dict(self._discovery_errors)

    def discover(self, *, group: str = PLUGIN_ENTRY_POINT_GROUP) -> tuple[str, ...]:
        entry_points = metadata.entry_points()
        if hasattr(entry_points, "select"):
            selected = entry_points.select(group=group)
        else:
            selected = entry_points.get(group, ())
        loaded: list[str] = []
        for entry_point in selected:
            try:
                plugin = entry_point.load()
                if callable(plugin) and not hasattr(plugin, "manifest"):
                    plugin = plugin()
                if not hasattr(plugin, "manifest") or not hasattr(plugin, "probe"):
                    raise TypeError(f"entry point {entry_point.name!r} is not a RouteInfra plugin")
                self.register(plugin)
            except Exception as exc:
                self._discovery_errors[entry_point.name] = f"{type(exc).__name__}: {exc}"
                continue
            loaded.append(plugin.manifest.plugin_id)
        return tuple(loaded)

    def discover_all(
        self,
        *,
        include_builtins: bool = True,
        group: str = PLUGIN_ENTRY_POINT_GROUP,
    ) -> tuple[str, ...]:
        if include_builtins:
            from .builtin import builtin_plugins

            for plugin in builtin_plugins():
                self.register(plugin, replace=True)
        self.discover(group=group)
        return tuple(plugin.manifest.plugin_id for plugin in self.values())
