# SPDX-License-Identifier: Apache-2.0
"""Ordered verification and hardware-evaluation funnel."""

from __future__ import annotations

import math
import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Protocol

from .archive import Candidate, Evidence
from .contracts import AssuranceLane, SymbolicStatus
from .operator_contracts import (
    OperatorGateDecision,
    OperatorSpec,
    validate_operator_change,
)
from .search import Evaluation, SearchPhase


class Stage(str, Enum):
    BUILD = "build"
    CORRECTNESS = "correctness"
    SYMBOLIC = "symbolic"
    HARDWARE = "hardware"
    INTEGRATION = "integration"


class StageStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"
    TIMEOUT = "timeout"
    UNSUPPORTED = "unsupported"
    NOT_APPLICABLE = "not_applicable"


@dataclass(frozen=True)
class StageResult:
    stage: Stage
    status: StageStatus
    duration_ms: float = 0.0
    artifact_digest: str | None = None
    proof_scope_digest: str | None = None
    counterexample_digest: str | None = None
    failure_digest: str | None = None
    speedup: float | None = None
    metrics: Mapping[str, float | str | bool] = field(default_factory=dict)
    detail: str = ""

    def __post_init__(self) -> None:
        if not math.isfinite(self.duration_ms) or self.duration_ms < 0:
            raise ValueError("duration_ms must be finite and >= 0")
        if self.speedup is not None and (
            not math.isfinite(self.speedup) or self.speedup <= 0
        ):
            raise ValueError("speedup must be finite and > 0")
        if self.stage is Stage.SYMBOLIC and self.status is StageStatus.PASS:
            if not self.proof_scope_digest:
                raise ValueError("symbolic PASS requires a proof scope digest")
        if self.stage is Stage.SYMBOLIC and self.status is StageStatus.FAIL:
            if not self.counterexample_digest and not self.failure_digest:
                raise ValueError(
                    "symbolic FAIL requires a counterexample or failure digest"
                )
        if self.stage is Stage.HARDWARE and self.status is StageStatus.PASS:
            if self.speedup is None:
                raise ValueError("hardware PASS requires a measured speedup")


class StageAdapter(Protocol):
    def run(self, candidate: Candidate) -> StageResult: ...


@dataclass(frozen=True)
class FunnelPolicy:
    lane: AssuranceLane
    symbolic_after_correctness_failure: bool = False


class EvaluationFunnel:
    """Run build→correctness→symbolic→hardware→integration in fixed order.

    Adapters are supplied by the caller and must execute in an isolated,
    provenance-preserving environment. Unsupported and unknown outcomes are
    explicit and stop promotion; the funnel never treats them as success.
    """

    def __init__(
        self,
        *,
        policy: FunnelPolicy,
        build: StageAdapter,
        correctness: StageAdapter,
        symbolic: StageAdapter,
        hardware: StageAdapter,
        integration: StageAdapter,
        operator_spec: OperatorSpec | None = None,
    ) -> None:
        self.policy = policy
        self.operator_spec = operator_spec
        self.adapters = (
            (Stage.BUILD, build),
            (Stage.CORRECTNESS, correctness),
            (Stage.SYMBOLIC, symbolic),
            (Stage.HARDWARE, hardware),
            (Stage.INTEGRATION, integration),
        )

    def evaluate(self, candidate: Candidate) -> Evaluation:
        results: list[StageResult] = []
        phases: list[SearchPhase] = []
        symbolic_status = SymbolicStatus.NOT_APPLICABLE
        proof_scope_digest = None
        counterexample_digest = None
        failure_digest = None
        correctness_passed = False
        measurement_valid = False
        speedup = 1.0

        phase_for_stage = {
            Stage.BUILD: SearchPhase.BUILD_VERIFY,
            Stage.CORRECTNESS: SearchPhase.BUILD_VERIFY,
            Stage.SYMBOLIC: SearchPhase.SYMBOLIC_VERIFY,
            Stage.HARDWARE: SearchPhase.PROFILE_BENCH,
            Stage.INTEGRATION: SearchPhase.INTEGRATION_GATE,
        }

        operator_gate: OperatorGateDecision | None = None
        if candidate.operator_change_receipt is not None:
            phases.append(SearchPhase.OPERATOR_CONTRACT_GATE)
            # The protocol spec is represented by its immutable digest and
            # tolerances in the receipt's expected semantic contract registry.
            # A caller must supply a gate-backed spec through the funnel.
            if self.operator_spec is None:
                operator_gate = OperatorGateDecision(
                    False, ("OPERATOR_SPEC_REGISTRY_UNAVAILABLE",), ()
                )
            else:
                operator_gate = validate_operator_change(
                    candidate.operator_change_receipt,
                    self.operator_spec,
                    candidate_artifact_digest=candidate.artifact_digest,
                )
            if not operator_gate.passed:
                return self._result(
                    candidate,
                    results,
                    phases,
                    symbolic_status,
                    correctness_passed,
                    measurement_valid,
                    speedup,
                    proof_scope_digest,
                    counterexample_digest,
                    failure_digest,
                    operator_gate=operator_gate,
                )

        for stage, adapter in self.adapters:
            if stage is Stage.SYMBOLIC and self.policy.lane is AssuranceLane.EMPIRICAL:
                result = StageResult(stage, StageStatus.NOT_APPLICABLE)
            else:
                result = adapter.run(candidate)
                if result.stage is not stage:
                    raise ValueError(
                        f"{stage.value} adapter returned {result.stage.value} result"
                    )
            results.append(result)
            phases.append(phase_for_stage[stage])

            if stage is Stage.SYMBOLIC:
                symbolic_status = SymbolicStatus(result.status.value)
                proof_scope_digest = result.proof_scope_digest
                counterexample_digest = result.counterexample_digest
                failure_digest = result.failure_digest

            if stage is Stage.CORRECTNESS:
                correctness_passed = result.status is StageStatus.PASS
                if (
                    not correctness_passed
                    and self.policy.symbolic_after_correctness_failure
                    and self.policy.lane is AssuranceLane.FORMAL
                ):
                    # Research diagnostic only: inspect the same candidate's
                    # scoped proof outcome, but never profile or promote it.
                    continue
            elif stage is Stage.HARDWARE:
                speedup = result.speedup or 1.0
                measurement_valid = result.status is StageStatus.PASS
            elif stage is Stage.INTEGRATION and result.status is not StageStatus.PASS:
                correctness_passed = False

            if stage is Stage.SYMBOLIC and not correctness_passed:
                return self._result(
                    candidate,
                    results,
                    phases,
                    symbolic_status,
                    correctness_passed,
                    False,
                    speedup,
                    proof_scope_digest,
                    counterexample_digest,
                    failure_digest,
                    operator_gate=operator_gate,
                )
            if result.status is StageStatus.PASS:
                continue
            if stage is Stage.SYMBOLIC and (
                self.policy.lane is AssuranceLane.EMPIRICAL
                and result.status is StageStatus.NOT_APPLICABLE
            ):
                continue
            # A formal candidate must have a scoped proof before profiling.
            # Other failed stages stop immediately and are never promoted.
            if stage is Stage.SYMBOLIC and self.policy.lane is AssuranceLane.FORMAL:
                return self._result(
                    candidate,
                    results,
                    phases,
                    symbolic_status,
                    correctness_passed,
                    False,
                    speedup,
                    proof_scope_digest,
                    counterexample_digest,
                    failure_digest,
                    operator_gate=operator_gate,
                )
            if stage is Stage.INTEGRATION:
                measurement_valid = False
            return self._result(
                candidate,
                results,
                phases,
                symbolic_status,
                correctness_passed,
                measurement_valid,
                speedup,
                proof_scope_digest,
                counterexample_digest,
                failure_digest,
                operator_gate=operator_gate,
            )

        return self._result(
            candidate,
            results,
            phases,
            symbolic_status,
            correctness_passed,
            measurement_valid,
            speedup,
            proof_scope_digest,
            counterexample_digest,
            failure_digest,
            operator_gate=operator_gate,
        )

    def _result(
        self,
        candidate: Candidate,
        results: list[StageResult],
        phases: list[SearchPhase],
        symbolic_status: SymbolicStatus,
        correctness_passed: bool,
        measurement_valid: bool,
        speedup: float,
        proof_scope_digest: str | None,
        counterexample_digest: str | None,
        failure_digest: str | None,
        *,
        operator_gate: OperatorGateDecision | None = None,
    ) -> Evaluation:
        receipt_payload = {
            "candidate_id": candidate.candidate_id,
            "artifact_digest": candidate.artifact_digest,
            "lane": self.policy.lane.value,
            "operator_change_receipt": (
                candidate.operator_change_receipt.to_record()
                if candidate.operator_change_receipt is not None else None
            ),
            "operator_gate": operator_gate.to_record() if operator_gate is not None else None,
            "stages": [
                {
                    "stage": item.stage.value,
                    "status": item.status.value,
                    "artifact_digest": item.artifact_digest,
                    "proof_scope_digest": item.proof_scope_digest,
                    "counterexample_digest": item.counterexample_digest,
                    "failure_digest": item.failure_digest,
                    "duration_ms": item.duration_ms,
                    "speedup": item.speedup,
                    "metrics": dict(item.metrics),
                    "detail": item.detail,
                }
                for item in results
            ],
        }
        receipt_digest = hashlib.sha256(
            json.dumps(receipt_payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        evidence = Evidence(
            lane=self.policy.lane,
            symbolic_status=symbolic_status,
            correctness_passed=correctness_passed,
            measurement_valid=measurement_valid,
            speedup=speedup,
            receipt_id=f"routeinfra-evaluation:sha256:{receipt_digest}",
            proof_scope_digest=proof_scope_digest,
            counterexample_digest=counterexample_digest,
            failure_digest=failure_digest,
        )
        card = {
            "candidate_id": candidate.candidate_id,
            "operator_change_receipt": (
                candidate.operator_change_receipt.to_record()
                if candidate.operator_change_receipt is not None else None
            ),
            "operator_gate": operator_gate.to_record() if operator_gate is not None else None,
            "stages": [
                {
                    "stage": result.stage.value,
                    "status": result.status.value,
                    "duration_ms": result.duration_ms,
                    "artifact_digest": result.artifact_digest,
                    "proof_scope_digest": result.proof_scope_digest,
                    "counterexample_digest": result.counterexample_digest,
                    "failure_digest": result.failure_digest,
                    "detail": result.detail,
                    "metrics": dict(result.metrics),
                }
                for result in results
            ],
            "speedup": speedup if measurement_valid else None,
        }
        return Evaluation(
            evidence=evidence,
            diagnostic_card=card,
            stage_results=tuple(results),
            phases=tuple(dict.fromkeys(phases)),
        )
