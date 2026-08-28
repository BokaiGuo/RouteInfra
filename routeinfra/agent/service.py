# SPDX-License-Identifier: Apache-2.0
"""Node Agent execution boundary."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Mapping, Optional

from routeinfra.contracts import ExecutionPlan
from routeinfra.control.security import PlanSigner, PlanVerificationError
from routeinfra.plugins import (
    DeviceSnapshot,
    PluginRegistry,
    builtin_plugin_registry,
    discover_device_snapshot,
)

from .lifecycle import ColdLoadManager, Loader, Unloader


class AgentService:
    def __init__(
        self,
        *,
        node_id: str,
        signer: PlanSigner,
        lifecycle: ColdLoadManager,
        device_snapshot_provider: Optional[Callable[[], DeviceSnapshot]] = None,
        plugin_registry: Optional[PluginRegistry] = None,
    ) -> None:
        self.node_id = node_id
        self.signer = signer
        self.lifecycle = lifecycle
        self.device_snapshot_provider = device_snapshot_provider or discover_device_snapshot
        self.plugin_registry = plugin_registry or builtin_plugin_registry()
        self.plugin_registry.discover()

    def _validate_composition(self, plan: ExecutionPlan) -> None:
        """Re-check the signed composition against current Agent-local facts."""
        composition_id = plan.profile.composition_id
        if not composition_id:
            return
        option_composition_id = plan.profile.options.get("routeinfra_composition_id")
        if option_composition_id and str(option_composition_id) != composition_id:
            raise PlanVerificationError("composition option identity does not match composition id")
        bindings = tuple(plan.profile.component_bindings)
        if not bindings:
            raise PlanVerificationError("composition plan has no component bindings")
        roles: set[str] = set()
        device = self.device_snapshot_provider()
        registry = self.plugin_registry
        if device.device_kind.lower() != plan.profile.device_kind.lower():
            raise PlanVerificationError(
                f"composition device kind {plan.profile.device_kind!r} does not match current "
                f"device kind {device.device_kind!r}"
            )
        for raw_binding in bindings:
            binding = dict(raw_binding) if isinstance(raw_binding, Mapping) else {}
            role = str(binding.get("role") or "")
            plugin_id = str(binding.get("plugin_id") or "")
            if not role or not plugin_id:
                raise PlanVerificationError("composition contains an incomplete component binding")
            if role in roles:
                raise PlanVerificationError(f"composition binds component role {role!r} more than once")
            roles.add(role)
            bound_device = binding.get("device_fingerprint")
            if bound_device and str(bound_device) != device.fingerprint:
                raise PlanVerificationError(
                    f"component {plugin_id!r} device fingerprint does not match current device fingerprint"
                )
            options = binding.get("options")
            manifest_fingerprint = (
                dict(options).get("manifest_fingerprint")
                if isinstance(options, Mapping)
                else None
            )
            if manifest_fingerprint:
                try:
                    local_manifest = registry.get(plugin_id).manifest
                except KeyError as exc:
                    raise PlanVerificationError(
                        f"composition plugin {plugin_id!r} is not installed on this Agent"
                    ) from exc
                if local_manifest.fingerprint != str(manifest_fingerprint):
                    raise PlanVerificationError(
                        f"composition plugin {plugin_id!r} manifest fingerprint does not match Agent"
                    )

    def execute(
        self,
        plan: ExecutionPlan,
        payload: dict[str, Any],
        *,
        load: Loader,
        invoke: Callable[[Any, dict[str, Any]], Any],
        unload: Optional[Unloader] = None,
        now: Optional[datetime] = None,
    ) -> Any:
        self.signer.verify(plan, expected_node_id=self.node_id, now=now)
        self._validate_composition(plan)
        self.lifecycle.ensure_loaded(plan, load, unload=unload)
        with self.lifecycle.lease(plan) as instance:
            return invoke(instance.runtime, payload)
