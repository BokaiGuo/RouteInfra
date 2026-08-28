# SPDX-License-Identifier: Apache-2.0
"""Model-specific plugin evidence generation."""

from __future__ import annotations

from datetime import timedelta
from typing import Any, Callable, Mapping, Optional

from routeinfra.contracts import (
    CapabilityReceipt,
    CapabilityState,
    ExecutionProfile,
    FailureCode,
    ModelVariant,
)
from routeinfra.evidence import CapabilityVerifier

from .registry import RouteInfraPlugin
from .types import DeviceSnapshot, PluginProbeResult, PluginState


class PluginCapabilityVerifier:
    """Run one exact plugin lifecycle and emit an auditable capability receipt."""

    def __init__(self, *, valid_for: timedelta = timedelta(hours=24)) -> None:
        self.valid_for = valid_for

    def verify(
        self,
        *,
        plugin: RouteInfraPlugin,
        node_id: str,
        runtime_version: str,
        runtime_fingerprint: str,
        device: DeviceSnapshot,
        model: ModelVariant,
        profile: ExecutionProfile,
        generate: Callable[[Any], Optional[Mapping[str, float]]],
    ) -> CapabilityReceipt:
        probe = plugin.probe(device)
        if probe.state is PluginState.UNAVAILABLE:
            return CapabilityReceipt.create(
                node_id=node_id,
                state=CapabilityState.UNAVAILABLE,
                runtime_version=runtime_version,
                runtime_fingerprint=runtime_fingerprint,
                device_fingerprint=device.fingerprint,
                model=model,
                profile=profile,
                checks={"load": False, "generate": False},
                valid_for=self.valid_for,
                failure_code=probe.failure_code or FailureCode.RUNTIME_UNHEALTHY,
                failure_detail=probe.detail or "plugin probe reported unavailable",
            )

        verifier = CapabilityVerifier(valid_for=self.valid_for)
        return verifier.verify(
            node_id=node_id,
            runtime_version=runtime_version,
            runtime_fingerprint=runtime_fingerprint,
            device_fingerprint=device.fingerprint,
            model=model,
            profile=profile,
            load=lambda: plugin.load(model=model, profile=profile, device=device),
            generate=generate,
            unload=plugin.unload,
        )

    @staticmethod
    def promote_probe(plugin: RouteInfraPlugin, receipt: CapabilityReceipt) -> PluginProbeResult:
        """Turn a model-specific receipt into the probe state used by the compiler."""
        if receipt.state is CapabilityState.VERIFIED:
            state = PluginState.VERIFIED
        elif receipt.state is CapabilityState.EXPERIMENTAL:
            state = PluginState.EXPERIMENTAL
        else:
            state = PluginState.UNAVAILABLE
        return PluginProbeResult(
            plugin_id=plugin.manifest.plugin_id,
            version=plugin.manifest.version,
            state=state,
            checks=dict(receipt.checks),
            detail=(
                "model-specific capability receipt verified"
                if state is PluginState.VERIFIED
                else receipt.failure_detail
            ),
            failure_code=receipt.failure_code,
        )
