# SPDX-License-Identifier: Apache-2.0
"""ReAct-style optimization loop over pluggable proposal and evaluation seams."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Protocol

from .archive import Candidate, Evidence, MAPElitesArchive


class SearchPhase(str, Enum):
    SELECT_PARENT = "select_parent"
    DIAGNOSE = "diagnose"
    OPERATOR_CONTRACT_GATE = "operator_contract_gate"
    PATCH = "patch"
    EVALUATE = "evaluate"
    BUILD_VERIFY = "build_verify"
    SYMBOLIC_VERIFY = "symbolic_verify"
    PROFILE_BENCH = "profile_bench"
    INTEGRATION_GATE = "integration_gate"
    ARCHIVE_UPDATE = "archive_update"


@dataclass(frozen=True)
class Diagnosis:
    bottleneck: str
    hypothesis: str
    evidence_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.bottleneck.strip() or not self.hypothesis.strip():
            raise ValueError("diagnosis requires a bottleneck and hypothesis")


@dataclass(frozen=True)
class Evaluation:
    evidence: Evidence
    diagnostic_card: object
    stage_results: tuple[object, ...] = ()
    phases: tuple[SearchPhase, ...] = (SearchPhase.EVALUATE,)


class ReActAgent(Protocol):
    """Model-backed or deterministic proposer; implementation is caller-owned."""

    def diagnose(
        self,
        parent: Candidate,
        parent_card: object,
        failure_memory: tuple[str, ...],
    ) -> Diagnosis: ...

    def propose(self, parent: Candidate, diagnosis: Diagnosis) -> Candidate: ...


class CandidateEvaluator(Protocol):
    """Harness seam; should bind all results to the candidate artifact digest."""

    def evaluate(self, candidate: Candidate) -> Evaluation: ...


@dataclass(frozen=True)
class TrialRecord:
    parent_id: str
    candidate: Candidate
    diagnosis: Diagnosis
    evaluation: Evaluation
    retained: bool
    phases: tuple[SearchPhase, ...]


@dataclass(frozen=True)
class SearchResult:
    seed: Candidate
    trials: tuple[TrialRecord, ...]
    best_candidate: Candidate


class PerformanceEvolution:
    """Bounded parent→diagnose→propose→evaluate→archive search controller.

    This controller never executes candidate code itself. Implementations of
    ``CandidateEvaluator`` own isolation, verifier/hardware-oracle execution,
    provenance and resource controls.
    """

    def __init__(
        self,
        *,
        archive: MAPElitesArchive,
        agent: ReActAgent,
        evaluator: CandidateEvaluator,
    ) -> None:
        self.archive = archive
        self.agent = agent
        self.evaluator = evaluator
        self._cards: dict[str, object] = {}
        self._failures: dict[str, list[str]] = {}

    def run(
        self,
        *,
        seed: Candidate,
        seed_evaluation: Evaluation,
        budget: int,
        on_trial: Callable[[TrialRecord], None] | None = None,
    ) -> SearchResult:
        if budget < 0:
            raise ValueError("budget must be >= 0")
        if not seed_evaluation.evidence.eligible_for_archive:
            raise ValueError("seed must pass the archive's evidence admission gate")
        if seed_evaluation.evidence.lane is not self.archive.lane:
            raise ValueError("seed assurance lane does not match archive")
        if not self.archive.add(seed, seed_evaluation.evidence):
            raise ValueError("seed was not admitted to the archive")

        self._cards[seed.candidate_id] = seed_evaluation.diagnostic_card
        trials: list[TrialRecord] = []
        for _ in range(budget):
            phases = [SearchPhase.SELECT_PARENT]
            parent = self.archive.select_parent()
            phases.append(SearchPhase.DIAGNOSE)
            diagnosis = self.agent.diagnose(
                parent,
                self._cards.get(parent.candidate_id),
                tuple(self._failures.get(parent.candidate_id, ())),
            )
            phases.append(SearchPhase.PATCH)
            candidate = self.agent.propose(parent, diagnosis)
            if candidate.parent_id != parent.candidate_id:
                raise ValueError("proposed candidate must identify its selected parent")
            evaluation = self.evaluator.evaluate(candidate)
            phases.extend(evaluation.phases)
            phases.append(SearchPhase.ARCHIVE_UPDATE)
            retained = self.archive.add(candidate, evaluation.evidence)
            self._cards[candidate.candidate_id] = evaluation.diagnostic_card
            if not evaluation.evidence.eligible_for_archive:
                self._failures.setdefault(parent.candidate_id, []).append(
                    _failure_memory_entry(diagnosis, evaluation)
                )
            record = TrialRecord(
                parent_id=parent.candidate_id,
                candidate=candidate,
                diagnosis=diagnosis,
                evaluation=evaluation,
                retained=retained,
                phases=tuple(phases),
            )
            trials.append(record)
            if on_trial is not None:
                on_trial(record)

        return SearchResult(
            seed=seed,
            trials=tuple(trials),
            best_candidate=self.archive.best_candidate,
        )


def _failure_memory_entry(diagnosis: Diagnosis, evaluation: Evaluation) -> str:
    failed_stages = []
    for result in evaluation.stage_results:
        status = getattr(getattr(result, "status", None), "value", None)
        if status in ("pass", "not_applicable"):
            continue
        detail = str(getattr(result, "detail", ""))
        failed_stages.append(
            {
                "stage": getattr(getattr(result, "stage", None), "value", "unknown"),
                "status": status or "unknown",
                "detail_digest": (
                    f"sha256:{hashlib.sha256(detail.encode()).hexdigest()}"
                    if detail
                    else None
                ),
                "failure_digest": getattr(result, "failure_digest", None),
                "counterexample_digest": getattr(result, "counterexample_digest", None),
            }
        )
    return json.dumps(
        {
            "hypothesis": diagnosis.hypothesis,
            "receipt_id": evaluation.evidence.receipt_id,
            "failure_digest": evaluation.evidence.failure_digest,
            "counterexample_digest": evaluation.evidence.counterexample_digest,
            "failed_stages": failed_stages,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
