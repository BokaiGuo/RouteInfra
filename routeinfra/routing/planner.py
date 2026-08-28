# SPDX-License-Identifier: Apache-2.0
"""Evidence-gated, SLO-constrained Pareto routing."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Optional, Protocol, Sequence
from uuid import uuid4

from routeinfra.contracts import (
    CandidateAssessment,
    CapabilityReceipt,
    CapabilityState,
    ExecutionPlan,
    ExecutionProfile,
    FailureCode,
    ModelVariant,
    QualityReceipt,
    RouteReceipt,
    RouteRequest,
    utc_now,
    capability_receipt_from_dict,
    execution_profile_from_dict,
    model_variant_from_dict,
    quality_receipt_from_dict,
)
from routeinfra.plugins import CompositionReceipt, DeviceSnapshot, ExecutionComposition


@dataclass(frozen=True)
class RoutingCandidate:
    node_id: str
    agent_endpoint: str
    model: ModelVariant
    profile: ExecutionProfile
    capability: CapabilityReceipt
    quality_receipts: tuple[QualityReceipt, ...] = ()
    loaded: bool = False
    free_memory_bytes: Optional[int] = None
    queue_depth: int = 0
    queue_delay_ms: float = 0.0
    kv_hit_tokens: int = 0
    pinned: bool = False
    device_snapshot: Optional[DeviceSnapshot] = None
    plugin_candidates: tuple[dict[str, Any], ...] = ()
    composition: Optional[ExecutionComposition] = None
    composition_receipt: Optional[CompositionReceipt] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "agent_endpoint": self.agent_endpoint,
            "model": self.model.to_dict(),
            "profile": self.profile.to_dict(),
            "capability": self.capability.to_dict(),
            "quality_receipts": [item.to_dict() for item in self.quality_receipts],
            "loaded": self.loaded,
            "free_memory_bytes": self.free_memory_bytes,
            "queue_depth": self.queue_depth,
            "queue_delay_ms": self.queue_delay_ms,
            "kv_hit_tokens": self.kv_hit_tokens,
            "pinned": self.pinned,
            "device_snapshot": self.device_snapshot.to_dict() if self.device_snapshot else None,
            "plugin_candidates": [dict(item) for item in self.plugin_candidates],
            "composition": self.composition.to_dict() if self.composition else None,
            "composition_receipt": self.composition_receipt.to_dict() if self.composition_receipt else None,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RoutingCandidate":
        return cls(
            node_id=str(payload["node_id"]),
            agent_endpoint=str(payload["agent_endpoint"]),
            model=model_variant_from_dict(payload["model"]),
            profile=execution_profile_from_dict(payload["profile"]),
            capability=capability_receipt_from_dict(payload["capability"]),
            quality_receipts=tuple(
                quality_receipt_from_dict(item) for item in payload.get("quality_receipts") or ()
            ),
            loaded=bool(payload.get("loaded", False)),
            free_memory_bytes=(
                int(payload["free_memory_bytes"])
                if payload.get("free_memory_bytes") is not None
                else None
            ),
            queue_depth=int(payload.get("queue_depth") or 0),
            queue_delay_ms=float(payload.get("queue_delay_ms") or 0.0),
            kv_hit_tokens=int(payload.get("kv_hit_tokens") or 0),
            pinned=bool(payload.get("pinned", False)),
            device_snapshot=(
                DeviceSnapshot.from_dict(payload["device_snapshot"])
                if payload.get("device_snapshot") else None
            ),
            plugin_candidates=tuple(dict(item) for item in payload.get("plugin_candidates") or ()),
            composition=(
                ExecutionComposition.from_dict(payload["composition"])
                if payload.get("composition") else None
            ),
            composition_receipt=(
                CompositionReceipt.from_dict(payload["composition_receipt"])
                if payload.get("composition_receipt") else None
            ),
        )


@dataclass(frozen=True)
class _FeasibleCandidate:
    candidate: RoutingCandidate
    predicted: dict[str, float]
    quality: float


class CandidateRanker(Protocol):
    def score(self, candidate: RoutingCandidate, predicted: dict[str, float], request: RouteRequest) -> float:
        ...


class ShadowPolicy(Protocol):
    def choose(self, candidates: Sequence[RoutingCandidate], request: RouteRequest) -> RoutingCandidate:
        ...


class NoFeasiblePlan(RuntimeError):
    def __init__(self, receipt: RouteReceipt) -> None:
        super().__init__(FailureCode.NO_FEASIBLE_PLAN.value)
        self.receipt = receipt


def _valid_quality(candidate: RoutingCandidate, now: datetime) -> Optional[float]:
    scores = [receipt.score for receipt in candidate.quality_receipts if receipt.is_valid_at(now)]
    return max(scores) if scores else None


def _predicted(candidate: RoutingCandidate) -> dict[str, float]:
    metrics = {str(key): float(value) for key, value in candidate.capability.metrics.items()}
    queue_penalty = max(0.0, float(candidate.queue_depth) * float(candidate.queue_delay_ms))
    cold_penalty = 0.0 if candidate.loaded else max(0.0, metrics.get("cold_start_ms", 0.0))
    metrics["ttft_ms"] = metrics.get("ttft_ms", float("inf")) + queue_penalty + cold_penalty
    metrics["latency_ms"] = metrics.get("latency_ms", float("inf")) + queue_penalty + cold_penalty
    metrics.setdefault("tpot_ms", float("inf"))
    metrics.setdefault("memory_bytes", float("inf"))
    metrics.setdefault("throughput_tps", 0.0)
    metrics.setdefault("cost", float("inf"))
    metrics["cold_start_ms"] = cold_penalty
    metrics["queue_penalty_ms"] = queue_penalty
    metrics["kv_hit_tokens"] = float(candidate.kv_hit_tokens)
    return metrics


def _dominates(left: _FeasibleCandidate, right: _FeasibleCandidate) -> bool:
    minimize = ("ttft_ms", "tpot_ms", "latency_ms", "memory_bytes", "cost")
    maximize = ("throughput_tps", "kv_hit_tokens")
    no_worse = all(left.predicted[key] <= right.predicted[key] for key in minimize)
    no_worse = no_worse and all(left.predicted[key] >= right.predicted[key] for key in maximize)
    no_worse = no_worse and left.quality >= right.quality
    strictly_better = any(left.predicted[key] < right.predicted[key] for key in minimize)
    strictly_better = strictly_better or any(
        left.predicted[key] > right.predicted[key] for key in maximize
    )
    strictly_better = strictly_better or left.quality > right.quality
    return no_worse and strictly_better


def pareto_front(candidates: Sequence[_FeasibleCandidate]) -> list[_FeasibleCandidate]:
    return [
        candidate
        for candidate in candidates
        if not any(other is not candidate and _dominates(other, candidate) for other in candidates)
    ]


class EvidenceRouter:
    def __init__(
        self,
        *,
        ranker: Optional[CandidateRanker] = None,
        shadow_policy: Optional[ShadowPolicy] = None,
        plan_ttl: timedelta = timedelta(seconds=30),
    ) -> None:
        self.ranker = ranker
        self.shadow_policy = shadow_policy
        self.plan_ttl = plan_ttl

    def route(
        self,
        request: RouteRequest,
        candidates: Sequence[RoutingCandidate],
        *,
        now: Optional[datetime] = None,
    ) -> RouteReceipt:
        timestamp = now or utc_now()
        group_candidates = [item for item in candidates if item.model.model_group == request.model_group]
        quality_scores = {
            item.model.variant_id: _valid_quality(item, timestamp) for item in group_candidates
        }
        valid_scores = [score for score in quality_scores.values() if score is not None]
        quality_ceiling = max(valid_scores) if valid_scores else None

        assessments: list[CandidateAssessment] = []
        feasible: list[_FeasibleCandidate] = []
        observed_device = next(
            (item.device_snapshot for item in candidates if item.device_snapshot is not None),
            None,
        )
        observed_plugins: list[dict[str, Any]] = []
        for item in candidates:
            for plugin in item.plugin_candidates:
                if plugin not in observed_plugins:
                    observed_plugins.append(dict(plugin))
        for candidate in candidates:
            rejection_codes: list[FailureCode] = []
            reasons: list[str] = []
            predicted = _predicted(candidate)
            capability = candidate.capability

            if candidate.model.model_group != request.model_group:
                rejection_codes.append(FailureCode.MODEL_NOT_REGISTERED)
            if request.pinned_variant_id and candidate.model.variant_id != request.pinned_variant_id:
                rejection_codes.append(FailureCode.MODEL_NOT_REGISTERED)
            if request.preferred_engines and candidate.profile.engine not in request.preferred_engines:
                rejection_codes.append(FailureCode.CAPABILITY_UNVERIFIED)
            if capability.state is not CapabilityState.VERIFIED:
                rejection_codes.append(FailureCode.CAPABILITY_UNVERIFIED)
            elif not capability.is_valid_at(timestamp):
                rejection_codes.append(FailureCode.CAPABILITY_EXPIRED)
            if candidate.device_snapshot is not None:
                if candidate.device_snapshot.device_kind.lower() != candidate.profile.device_kind.lower():
                    rejection_codes.append(FailureCode.DEVICE_UNSUPPORTED)
                if candidate.device_snapshot.fingerprint != capability.device_fingerprint:
                    rejection_codes.append(FailureCode.DEVICE_UNSUPPORTED)
            if capability.model != candidate.model or capability.profile != candidate.profile:
                if not (
                    capability.model == candidate.model
                    and capability.profile is not None
                    and capability.profile.profile_id == candidate.profile.profile_id
                ):
                    rejection_codes.append(FailureCode.CAPABILITY_UNVERIFIED)
            if candidate.composition is not None:
                if candidate.composition.model != candidate.model:
                    rejection_codes.append(FailureCode.COMPOSITION_UNVERIFIED)
                if candidate.composition.profile.profile_id != candidate.profile.profile_id:
                    rejection_codes.append(FailureCode.COMPOSITION_UNVERIFIED)
                if candidate.composition_receipt is None:
                    rejection_codes.append(FailureCode.COMPOSITION_UNVERIFIED)
            if candidate.composition_receipt is not None:
                if candidate.composition_receipt.state is not CapabilityState.VERIFIED:
                    rejection_codes.append(FailureCode.COMPOSITION_UNVERIFIED)
                elif not candidate.composition_receipt.is_valid_at(timestamp):
                    rejection_codes.append(FailureCode.CAPABILITY_EXPIRED)
                if candidate.composition is None or candidate.composition_receipt.composition_id != candidate.composition.composition_id:
                    rejection_codes.append(FailureCode.COMPOSITION_UNVERIFIED)
                if candidate.composition_receipt.model_identity != candidate.model.identity:
                    rejection_codes.append(FailureCode.COMPOSITION_UNVERIFIED)
                if candidate.composition_receipt.node_id != candidate.node_id:
                    rejection_codes.append(FailureCode.NODE_UNAVAILABLE)
                if candidate.composition_receipt.device_fingerprint != capability.device_fingerprint:
                    rejection_codes.append(FailureCode.DEVICE_UNSUPPORTED)

            quality = quality_scores.get(candidate.model.variant_id)
            quality_required = len(group_candidates) > 1 or request.slo.min_quality is not None
            if quality_required and quality is None:
                rejection_codes.append(FailureCode.QUALITY_UNVERIFIED)
            elif quality is not None:
                predicted["quality"] = quality
                if request.slo.min_quality is not None and quality < request.slo.min_quality:
                    rejection_codes.append(FailureCode.QUALITY_UNVERIFIED)
                if (
                    len(group_candidates) > 1
                    and not request.allow_quality_tradeoff
                    and quality_ceiling is not None
                    and quality < quality_ceiling
                ):
                    rejection_codes.append(FailureCode.QUALITY_UNVERIFIED)

            if not candidate.loaded and not request.allow_cold_start:
                rejection_codes.append(FailureCode.COLD_START_DEADLINE)
            if (
                candidate.free_memory_bytes is not None
                and predicted["memory_bytes"] > candidate.free_memory_bytes
            ):
                rejection_codes.append(FailureCode.INSUFFICIENT_MEMORY)
            slo = request.slo
            if slo.max_memory_bytes is not None and predicted["memory_bytes"] > slo.max_memory_bytes:
                rejection_codes.append(FailureCode.SLO_UNSATISFIABLE)
            if slo.max_ttft_ms is not None and predicted["ttft_ms"] > slo.max_ttft_ms:
                rejection_codes.append(FailureCode.SLO_UNSATISFIABLE)
            if slo.max_tpot_ms is not None and predicted["tpot_ms"] > slo.max_tpot_ms:
                rejection_codes.append(FailureCode.SLO_UNSATISFIABLE)
            if slo.max_latency_ms is not None and predicted["latency_ms"] > slo.max_latency_ms:
                rejection_codes.append(FailureCode.SLO_UNSATISFIABLE)
            if slo.max_cost is not None and predicted["cost"] > slo.max_cost:
                rejection_codes.append(FailureCode.SLO_UNSATISFIABLE)

            rejection_codes = list(dict.fromkeys(rejection_codes))
            if rejection_codes:
                reasons.extend(code.value for code in rejection_codes)
            else:
                reasons.append("passed exact capability, quality, memory, and SLO gates")
                feasible.append(
                    _FeasibleCandidate(candidate=candidate, predicted=predicted, quality=quality or 1.0)
                )
            assessments.append(
                CandidateAssessment(
                    node_id=candidate.node_id,
                    model_variant_id=candidate.model.variant_id,
                    profile_id=candidate.profile.profile_id,
                    feasible=not rejection_codes,
                    predicted=predicted,
                    reasons=tuple(reasons),
                    rejection_codes=tuple(rejection_codes),
                )
            )

        receipt_id = f"route-{uuid4().hex}"
        if not feasible:
            receipt = RouteReceipt(
                receipt_id=receipt_id,
                request=request.to_dict(),
                candidates=tuple(assessments),
                selected_plan=None,
                created_at=timestamp,
                failure_code=FailureCode.NO_FEASIBLE_PLAN,
                device_snapshot=observed_device.to_dict() if observed_device else {},
                plugin_candidates=tuple(observed_plugins),
                composition_candidates=tuple(
                    {
                        "model_variant_id": candidate.model.variant_id,
                        "profile_id": candidate.profile.profile_id,
                        "composition": candidate.composition.to_dict() if candidate.composition else None,
                        "composition_receipt": (
                            candidate.composition_receipt.to_dict()
                            if candidate.composition_receipt else None
                        ),
                    }
                    for candidate in candidates
                ),
            )
            raise NoFeasiblePlan(receipt)

        front = pareto_front(feasible)
        selected = max(front, key=lambda item: self._score(item, request))
        selected_candidate = selected.candidate
        selected_profile = (
            selected_candidate.composition.to_profile()
            if selected_candidate.composition is not None
            else selected_candidate.profile
        )
        plan = ExecutionPlan(
            plan_id=f"plan-{uuid4().hex}",
            request_id=request.request_id,
            node_id=selected_candidate.node_id,
            agent_endpoint=selected_candidate.agent_endpoint,
            model=selected_candidate.model,
            profile=selected_profile,
            issued_at=timestamp,
            expires_at=timestamp + self.plan_ttl,
            cold_start=not selected_candidate.loaded,
        )

        shadow_plan = None
        if self.shadow_policy is not None:
            shadow = self.shadow_policy.choose([item.candidate for item in feasible], request)
            shadow_plan = {
                "node_id": shadow.node_id,
                "model_variant_id": shadow.model.variant_id,
                "profile_id": shadow.profile.profile_id,
                "production_effect": False,
            }
        return RouteReceipt(
            receipt_id=receipt_id,
            request=request.to_dict(),
            candidates=tuple(assessments),
            selected_plan=plan,
            created_at=timestamp,
            shadow_plan=shadow_plan,
            device_snapshot=(
                selected_candidate.device_snapshot.to_dict()
                if selected_candidate.device_snapshot
                else (observed_device.to_dict() if observed_device else {})
            ),
            plugin_candidates=tuple(observed_plugins),
            composition_candidates=tuple(
                {
                    "model_variant_id": candidate.model.variant_id,
                    "profile_id": candidate.profile.profile_id,
                    "composition": candidate.composition.to_dict() if candidate.composition else None,
                    "composition_receipt": (
                        candidate.composition_receipt.to_dict()
                        if candidate.composition_receipt else None
                    ),
                }
                for candidate in candidates
            ),
        )

    def _score(self, candidate: _FeasibleCandidate, request: RouteRequest) -> float:
        if self.ranker is not None:
            return float(self.ranker.score(candidate.candidate, candidate.predicted, request))
        throughput = candidate.predicted["throughput_tps"]
        cost = max(candidate.predicted["cost"], 1e-9)
        ttft_penalty = candidate.predicted["ttft_ms"] / 1000.0
        return throughput / cost + candidate.quality - ttft_penalty
