# SPDX-License-Identifier: Apache-2.0
"""Compile verified component candidates into executable RouteInfra compositions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from itertools import product
from typing import Any, Optional, Sequence
from uuid import uuid4

from routeinfra.contracts import CapabilityReceipt, CapabilityState, ExecutionProfile, FailureCode, ModelVariant
from routeinfra.plugins import (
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


@dataclass(frozen=True)
class PluginCandidate:
    manifest: RoutePluginManifest
    probe: PluginProbeResult
    capability: Optional[CapabilityReceipt] = None

    def to_dict(self) -> dict:
        return {
            "manifest": self.manifest.to_dict(),
            "probe": self.probe.to_dict(),
            "capability": self.capability.to_dict() if self.capability else None,
        }


def discover_plugin_candidates(
    registry: Any,
    device: DeviceSnapshot,
    *,
    capabilities: Optional[dict[str, CapabilityReceipt]] = None,
) -> tuple[PluginCandidate, ...]:
    """Probe registered plugins without installing or loading anything.

    Capability receipts are deliberately supplied separately. A successful
    package/command probe only describes what is present on the host; it does
    not promote a plugin into an executable composition.
    """
    supplied = {str(key).lower(): value for key, value in (capabilities or {}).items()}
    return tuple(
        PluginCandidate(
            manifest=plugin.manifest,
            probe=plugin.probe(device),
            capability=supplied.get(plugin.manifest.plugin_id.lower()),
        )
        for plugin in registry.values()
    )


@dataclass(frozen=True)
class CompiledComposition:
    composition: Optional[ExecutionComposition]
    receipt: CompositionReceipt
    score: float = 0.0

    def to_dict(self) -> dict:
        return {
            "composition": self.composition.to_dict() if self.composition else None,
            "receipt": self.receipt.to_dict(),
            "score": self.score,
        }


DEFAULT_REQUIRED_ROLES = (ComponentRole.ENGINE, ComponentRole.DEVICE_BACKEND)
DEFAULT_OPTIONAL_ROLES = (
    ComponentRole.SCHEDULER,
    ComponentRole.KERNEL_PROVIDER,
    ComponentRole.KV_STORE,
    ComponentRole.KV_TRANSPORT,
    ComponentRole.MEMORY_TIER,
    ComponentRole.COLLECTIVE_PROVIDER,
)


class CompositionCompiler:
    """Turn role-aware plugin candidates into receipt-bound execution graphs."""

    def compile(
        self,
        *,
        model: ModelVariant,
        profile: ExecutionProfile,
        device: DeviceSnapshot,
        device_receipt: DeviceCapabilityReceipt,
        candidates: Sequence[PluginCandidate],
        policy: Optional[ComponentRoutePolicy] = None,
        required_roles: Sequence[ComponentRole] = DEFAULT_REQUIRED_ROLES,
        optional_roles: Sequence[ComponentRole] = DEFAULT_OPTIONAL_ROLES,
        now: Optional[datetime] = None,
    ) -> list[CompiledComposition]:
        route_policy = policy or ComponentRoutePolicy()
        required = tuple(dict.fromkeys(required_roles))
        optional = tuple(role for role in dict.fromkeys(optional_roles) if role not in required)
        role_candidates = {
            role: tuple(candidate for candidate in candidates if role in candidate.manifest.roles)
            for role in (*required, *optional)
        }

        missing_required = [role for role in required if not role_candidates[role]]
        if missing_required:
            return [
                self._failure(
                    model=model,
                    device=device,
                    code=FailureCode.PLUGIN_NOT_FOUND,
                    detail="missing required component roles: " + ", ".join(role.value for role in missing_required),
                    plugin_receipt_ids=(),
                )
            ]

        role_options: list[tuple[ComponentRole, tuple[Optional[PluginCandidate], ...]]] = []
        for role in (*required, *optional):
            values = role_candidates[role]
            role_options.append((role, tuple(values) if role in required else (None, *values)))

        results: list[CompiledComposition] = []
        for choices in product(*(options for _, options in role_options)):
            selected_by_role = {role: candidate for (role, _), candidate in zip(role_options, choices)}
            selected = tuple(candidate for candidate in choices if candidate is not None)
            results.append(
                self._compile_one(
                    model=model,
                    profile=profile,
                    device=device,
                    device_receipt=device_receipt,
                    selected_by_role=selected_by_role,
                    selected=selected,
                    policy=route_policy,
                    now=now,
                )
            )
        return results

    def _compile_one(
        self,
        *,
        model: ModelVariant,
        profile: ExecutionProfile,
        device: DeviceSnapshot,
        device_receipt: DeviceCapabilityReceipt,
        selected_by_role: dict[ComponentRole, Optional[PluginCandidate]],
        selected: Sequence[PluginCandidate],
        policy: ComponentRoutePolicy,
        now: Optional[datetime],
    ) -> CompiledComposition:
        composition_id = f"composition-{uuid4().hex}"
        rejection_codes: list[FailureCode] = []
        details: list[str] = []
        timestamp = now
        if device_receipt.device_fingerprint != device.fingerprint:
            rejection_codes.append(FailureCode.DEVICE_UNSUPPORTED)
            details.append("device receipt is not bound to the observed device fingerprint")
        elif not device_receipt.is_valid_at(timestamp):
            rejection_codes.append(FailureCode.CAPABILITY_EXPIRED)
            details.append("device capability receipt is expired or not verified")
        if not policy.allows_device(device.device_kind):
            rejection_codes.append(FailureCode.DEVICE_UNSUPPORTED)
            details.append(f"device kind {device.device_kind!r} is excluded by policy")

        manifests = [candidate.manifest for candidate in selected]
        bindings: list[ComponentBinding] = []
        receipt_ids: list[str] = []
        plugin_probes: list[dict] = []
        compatibility: dict[str, object] = {
            "device_fingerprint": device.fingerprint,
            "device_kind": device.device_kind,
            "runtime_version": device.runtime_version,
            "driver_version": device.driver_version,
            "plugins": {},
        }
        experimental = False
        for role, candidate in selected_by_role.items():
            if candidate is None:
                continue
            manifest = candidate.manifest
            receipt = candidate.capability
            if candidate.probe.plugin_id.lower() != manifest.plugin_id.lower():
                rejection_codes.append(FailureCode.COMPOSITION_UNVERIFIED)
                details.append(
                    f"probe identity {candidate.probe.plugin_id!r} does not match manifest "
                    f"{manifest.plugin_id!r}"
                )
            plugin_probes.append(candidate.probe.to_dict())
            compatibility_plugins = compatibility["plugins"]
            assert isinstance(compatibility_plugins, dict)
            compatibility_plugins[manifest.plugin_id] = {
                "manifest_fingerprint": manifest.fingerprint,
                "version": manifest.version,
                "role": role.value,
                "requires_protocols": list(manifest.requires_protocols),
                "provides_protocols": list(manifest.provides_protocols),
            }
            if not policy.allows_plugin(manifest.plugin_id):
                rejection_codes.append(FailureCode.PLUGIN_NOT_FOUND)
                details.append(f"plugin {manifest.plugin_id!r} is excluded by policy")
            if not manifest.supports(device=device, model=model, profile=profile):
                rejection_codes.append(FailureCode.DEVICE_UNSUPPORTED)
                details.append(f"plugin {manifest.plugin_id!r} does not support the model/profile/device tuple")
            if manifest.topology_requirements:
                topology_mismatches = [
                    key
                    for key, expected in manifest.topology_requirements.items()
                    if device.topology.get(key) != expected
                ]
                if topology_mismatches:
                    rejection_codes.append(FailureCode.DEVICE_UNSUPPORTED)
                    details.append(
                        f"plugin {manifest.plugin_id!r} topology requirements failed: "
                        + ", ".join(sorted(topology_mismatches))
                    )
            other_protocols = {
                protocol
                for other in manifests
                if other is not manifest
                for protocol in other.provides_protocols
            }
            missing_protocols = sorted(set(manifest.requires_protocols) - other_protocols)
            if missing_protocols:
                rejection_codes.append(FailureCode.PROTOCOL_INCOMPATIBLE)
                details.append(
                    f"plugin {manifest.plugin_id!r} requires unavailable protocols: {', '.join(missing_protocols)}"
                )
            if candidate.probe.state is PluginState.UNAVAILABLE:
                rejection_codes.append(candidate.probe.failure_code or FailureCode.RUNTIME_UNHEALTHY)
                details.append(candidate.probe.detail or f"plugin {manifest.plugin_id!r} is unavailable")
            elif candidate.probe.state not in {PluginState.VERIFIED, PluginState.EXPERIMENTAL}:
                rejection_codes.append(FailureCode.CAPABILITY_UNVERIFIED)
                details.append(f"plugin {manifest.plugin_id!r} is {candidate.probe.state.value}, not verified")
            if candidate.probe.state is PluginState.EXPERIMENTAL:
                experimental = True
                if not policy.allow_experimental:
                    rejection_codes.append(FailureCode.CAPABILITY_UNVERIFIED)
                    details.append(f"experimental plugin {manifest.plugin_id!r} is disabled by policy")
            if receipt is None:
                rejection_codes.append(FailureCode.CAPABILITY_UNVERIFIED)
                details.append(f"plugin {manifest.plugin_id!r} has no model-specific capability receipt")
            else:
                receipt_ids.append(receipt.receipt_id)
                if receipt.state is CapabilityState.EXPERIMENTAL:
                    experimental = True
                    if not policy.allow_experimental:
                        rejection_codes.append(FailureCode.CAPABILITY_UNVERIFIED)
                        details.append(f"experimental capability for {manifest.plugin_id!r} is disabled by policy")
                elif receipt.state is not CapabilityState.VERIFIED:
                    rejection_codes.append(FailureCode.CAPABILITY_UNVERIFIED)
                    details.append(f"capability receipt for {manifest.plugin_id!r} is not verified")
                elif not receipt.is_valid_at(timestamp):
                    rejection_codes.append(FailureCode.CAPABILITY_EXPIRED)
                    details.append(f"capability receipt for {manifest.plugin_id!r} is expired")
                if receipt.model != model:
                    rejection_codes.append(FailureCode.MODEL_NOT_REGISTERED)
                    details.append(f"capability receipt for {manifest.plugin_id!r} is bound to another model")
                if receipt.profile is None or receipt.profile.profile_id != profile.profile_id:
                    rejection_codes.append(FailureCode.CAPABILITY_UNVERIFIED)
                    details.append(f"capability receipt for {manifest.plugin_id!r} is bound to another profile")
                if receipt.device_fingerprint != device.fingerprint:
                    rejection_codes.append(FailureCode.DEVICE_UNSUPPORTED)
                    details.append(f"capability receipt for {manifest.plugin_id!r} is bound to another device")
            bindings.append(
                ComponentBinding(
                    role=role,
                    plugin_id=manifest.plugin_id,
                    plugin_version=manifest.version,
                    options={"manifest_fingerprint": manifest.fingerprint},
                    source_engine=profile.engine,
                    target_engine=profile.engine,
                    model_identity=model.identity,
                    tokenizer_digest=model.tokenizer_digest,
                    device_fingerprint=device.fingerprint,
                    runtime_fingerprint=(receipt.runtime_fingerprint if receipt else None),
                    kv_layout_fingerprint=profile.kv_layout_fingerprint,
                )
            )

        rejection_codes = list(dict.fromkeys(rejection_codes))
        if rejection_codes:
            return self._failure(
                model=model,
                device=device,
                code=rejection_codes[0],
                detail="; ".join(dict.fromkeys(details)),
                plugin_receipt_ids=receipt_ids,
                all_codes=rejection_codes,
                composition_id=composition_id,
            )

        composition = ExecutionComposition(
            composition_id=composition_id,
            model=model,
            profile=profile,
            bindings=tuple(bindings),
            compile_options={"device_fingerprint": device.fingerprint},
        )
        state = CapabilityState.EXPERIMENTAL if experimental else CapabilityState.VERIFIED
        receipt = CompositionReceipt.create(
            composition_id=composition_id,
            state=state,
            node_id=selected[0].capability.node_id if selected and selected[0].capability else "unknown",
            device_fingerprint=device.fingerprint,
            model_identity=model.identity,
            plugin_receipt_ids=receipt_ids,
            checks={"device": True, "plugins": True, "protocols": True, "composition": True},
            plugin_probes=plugin_probes,
            compatibility=compatibility,
        )
        preferred = sum(1 for item in bindings if item.plugin_id in policy.preferred_plugins)
        return CompiledComposition(composition=composition, receipt=receipt, score=float(preferred))

    @staticmethod
    def _failure(
        *,
        model: ModelVariant,
        device: DeviceSnapshot,
        code: FailureCode,
        detail: str,
        plugin_receipt_ids: Sequence[str],
        all_codes: Optional[Sequence[FailureCode]] = None,
        composition_id: Optional[str] = None,
    ) -> CompiledComposition:
        receipt = CompositionReceipt.create(
            composition_id=composition_id or f"composition-{uuid4().hex}",
            state=CapabilityState.UNAVAILABLE,
            node_id="unknown",
            device_fingerprint=device.fingerprint,
            model_identity=model.identity,
            plugin_receipt_ids=plugin_receipt_ids,
            checks={"device": False, "plugins": False, "composition": False},
            rejection_codes=tuple(all_codes or (code,)),
            failure_detail=detail,
            compatibility={
                "device_fingerprint": device.fingerprint,
                "model_identity": model.identity,
            },
        )
        return CompiledComposition(composition=None, receipt=receipt)
