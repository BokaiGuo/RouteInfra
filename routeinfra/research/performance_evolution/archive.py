# SPDX-License-Identifier: Apache-2.0
"""Quality-diversity archive for optimization candidates.

This module only manages immutable candidate identities and supplied evidence.
It does not execute patches, invoke verifiers, benchmark code, or claim that a
candidate is safe. Those responsibilities belong to isolated harness adapters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TypeAlias

from .contracts import AssuranceLane, SymbolicStatus
from .operator_contracts import OperatorChangeReceipt


Niche: TypeAlias = tuple[int, ...]


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    artifact_digest: str
    niche: Niche
    parent_id: str | None = None
    hypothesis: str = ""
    structural_step: bool = False
    operator_change_receipt: OperatorChangeReceipt | None = None

    def __post_init__(self) -> None:
        if not self.candidate_id or not self.artifact_digest:
            raise ValueError("candidate_id and artifact_digest are required")
        if not self.niche:
            raise ValueError("niche must contain at least one descriptor")
        if any(not isinstance(value, int) or value < 0 for value in self.niche):
            raise ValueError("niche coordinates must be non-negative integers")


@dataclass(frozen=True)
class Evidence:
    """Gate results and measured objective for one exact candidate artifact."""

    lane: AssuranceLane
    symbolic_status: SymbolicStatus
    correctness_passed: bool
    measurement_valid: bool
    speedup: float
    receipt_id: str
    proof_scope_digest: str | None = None
    counterexample_digest: str | None = None
    failure_digest: str | None = None

    def __post_init__(self) -> None:
        if not self.receipt_id:
            raise ValueError("receipt_id is required")
        if not math.isfinite(self.speedup) or self.speedup <= 0:
            raise ValueError("speedup must be finite and > 0")
        if self.lane is AssuranceLane.FORMAL:
            if self.symbolic_status is SymbolicStatus.PASS and not self.proof_scope_digest:
                raise ValueError("formal PASS requires a proof_scope_digest")
            if (
                self.symbolic_status is SymbolicStatus.FAIL
                and not self.counterexample_digest
                and not self.failure_digest
            ):
                raise ValueError(
                    "formal FAIL requires a counterexample_digest or failure_digest"
                )

    @property
    def eligible_for_archive(self) -> bool:
        if not self.correctness_passed or not self.measurement_valid:
            return False
        if self.lane is AssuranceLane.FORMAL:
            return self.symbolic_status is SymbolicStatus.PASS
        # Empirical-only results are kept distinct; unknown/failed proofs never
        # become empirical passes through this archive.
        return self.symbolic_status is SymbolicStatus.NOT_APPLICABLE


@dataclass
class _Entry:
    candidate: Candidate
    evidence: Evidence
    visits: int = 0
    grace_remaining: int = 0


class MAPElitesArchive:
    """MAP-Elites retention with UCB parent selection and a bounded incubator.

    Only candidates with eligible evidence are retained. Formal and
    empirical-only candidates use separate archives so an empirical result
    cannot replace or be presented as a proof-backed result.
    """

    def __init__(
        self,
        *,
        lane: AssuranceLane,
        exploration: float = 0.7,
        incubator_capacity: int = 3,
        grace_selections: int = 2,
        structural_retention_ratio: float = 0.85,
    ) -> None:
        if exploration < 0 or not math.isfinite(exploration):
            raise ValueError("exploration must be finite and >= 0")
        if incubator_capacity < 0 or grace_selections < 0:
            raise ValueError("incubator limits must be >= 0")
        if not 0 < structural_retention_ratio <= 1:
            raise ValueError("structural_retention_ratio must be in (0, 1]")
        self.lane = lane
        self.exploration = exploration
        self.incubator_capacity = incubator_capacity
        self.grace_selections = grace_selections
        self.structural_retention_ratio = structural_retention_ratio
        self._grid: dict[Niche, _Entry] = {}
        self._incubator: list[_Entry] = []
        self._candidate_ids: set[str] = set()
        self.total_selections = 0

    @property
    def candidates(self) -> tuple[Candidate, ...]:
        return tuple(entry.candidate for entry in self._grid.values())

    @property
    def incubator(self) -> tuple[Candidate, ...]:
        return tuple(entry.candidate for entry in self._incubator)

    @property
    def best_candidate(self) -> Candidate:
        entries = list(self._grid.values()) + self._incubator
        if not entries:
            raise LookupError("archive has no eligible candidates")
        return max(
            entries,
            key=lambda entry: (entry.evidence.speedup, entry.candidate.candidate_id),
        ).candidate

    def add(self, candidate: Candidate, evidence: Evidence) -> bool:
        """Retain an eligible candidate in its niche or incubator."""
        if candidate.candidate_id in self._candidate_ids:
            raise ValueError(f"duplicate candidate_id: {candidate.candidate_id}")
        if evidence.lane is not self.lane or not evidence.eligible_for_archive:
            return False

        self._candidate_ids.add(candidate.candidate_id)
        current = self._grid.get(candidate.niche)
        if current is None or evidence.speedup > current.evidence.speedup:
            self._grid[candidate.niche] = _Entry(candidate, evidence)
            return True

        if (
            candidate.structural_step
            and self.incubator_capacity > 0
            and self.grace_selections > 0
            and evidence.speedup
            >= current.evidence.speedup * self.structural_retention_ratio
        ):
            self._incubator.append(
                _Entry(candidate, evidence, grace_remaining=self.grace_selections)
            )
            self._incubator.sort(
                key=lambda entry: (-entry.evidence.speedup, entry.candidate.candidate_id)
            )
            del self._incubator[self.incubator_capacity:]
            return candidate in tuple(entry.candidate for entry in self._incubator)
        return False

    def select_parent(self) -> Candidate:
        """Choose a parent deterministically, spending incubator grace first."""
        incubating = next(
            (entry for entry in self._incubator if entry.grace_remaining > 0), None
        )
        if incubating is not None:
            incubating.grace_remaining -= 1
            incubating.visits += 1
            self.total_selections += 1
            return incubating.candidate

        entries = list(self._grid.values())
        if not entries:
            raise LookupError("archive has no eligible candidates")
        total = self.total_selections + 1
        selected = max(
            entries,
            key=lambda entry: (
                entry.evidence.speedup
                + self.exploration
                * math.sqrt(math.log(total + 1) / (entry.visits + 1)),
                entry.candidate.candidate_id,
            ),
        )
        selected.visits += 1
        self.total_selections += 1
        return selected.candidate
