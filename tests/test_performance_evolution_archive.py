# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest

from routeinfra.research.performance_evolution import (
    AssuranceLane,
    Candidate,
    Evidence,
    MAPElitesArchive,
    SymbolicStatus,
)


def candidate(
    candidate_id: str,
    niche: tuple[int, ...] = (0, 0),
    *,
    structural_step: bool = False,
) -> Candidate:
    return Candidate(
        candidate_id=candidate_id,
        artifact_digest=f"sha256:{candidate_id}",
        niche=niche,
        structural_step=structural_step,
    )


def evidence(
    speedup: float,
    *,
    lane: AssuranceLane = AssuranceLane.FORMAL,
    status: SymbolicStatus = SymbolicStatus.PASS,
    correctness: bool = True,
    measured: bool = True,
    receipt: str = "receipt",
) -> Evidence:
    return Evidence(
        lane=lane,
        symbolic_status=status,
        correctness_passed=correctness,
        measurement_valid=measured,
        speedup=speedup,
        receipt_id=receipt,
        proof_scope_digest="scope" if status is SymbolicStatus.PASS else None,
        counterexample_digest="cex" if status is SymbolicStatus.FAIL else None,
    )


@pytest.mark.parametrize(
    "status",
    [
        SymbolicStatus.FAIL,
        SymbolicStatus.UNKNOWN,
        SymbolicStatus.TIMEOUT,
        SymbolicStatus.UNSUPPORTED,
        SymbolicStatus.NOT_APPLICABLE,
    ],
)
def test_formal_archive_fails_closed_for_non_proof_outcomes(
    status: SymbolicStatus,
) -> None:
    archive = MAPElitesArchive(lane=AssuranceLane.FORMAL)

    assert not archive.add(candidate("not-proved"), evidence(1.2, status=status))
    assert archive.candidates == ()


def test_formal_pass_requires_scope_and_candidate_needs_valid_measurement() -> None:
    with pytest.raises(ValueError, match="proof_scope_digest"):
        Evidence(
            lane=AssuranceLane.FORMAL,
            symbolic_status=SymbolicStatus.PASS,
            correctness_passed=True,
            measurement_valid=True,
            speedup=1.1,
            receipt_id="r",
        )

    archive = MAPElitesArchive(lane=AssuranceLane.FORMAL)
    assert not archive.add(candidate("no-correctness"), evidence(1.1, correctness=False))
    assert not archive.add(candidate("no-measurement"), evidence(1.1, measured=False))


def test_empirical_archive_is_explicit_and_separate_from_formal_archive() -> None:
    empirical = MAPElitesArchive(lane=AssuranceLane.EMPIRICAL)
    formal = MAPElitesArchive(lane=AssuranceLane.FORMAL)
    item = candidate("empirical")

    assert empirical.add(
        item,
        evidence(
            1.05,
            lane=AssuranceLane.EMPIRICAL,
            status=SymbolicStatus.NOT_APPLICABLE,
        ),
    )
    assert not formal.add(
        candidate("other"),
        evidence(
            1.05,
            lane=AssuranceLane.EMPIRICAL,
            status=SymbolicStatus.NOT_APPLICABLE,
        ),
    )
    assert formal.candidates == ()
    assert empirical.candidates == (item,)


def test_map_elites_keeps_best_per_niche_and_preserves_structural_step() -> None:
    archive = MAPElitesArchive(
        lane=AssuranceLane.FORMAL,
        exploration=0.0,
        structural_retention_ratio=0.85,
    )
    champion = candidate("champion", (0, 0))
    other_niche = candidate("other", (1, 0))
    stepping_stone = candidate("stone", (0, 0), structural_step=True)

    assert archive.add(champion, evidence(1.2, receipt="r1"))
    assert archive.add(other_niche, evidence(1.1, receipt="r2"))
    assert archive.add(stepping_stone, evidence(1.03, receipt="r3"))
    assert set(archive.candidates) == {champion, other_niche}
    assert archive.incubator == (stepping_stone,)
    assert archive.select_parent() == stepping_stone
    assert archive.select_parent() == stepping_stone
    assert archive.select_parent() in {champion, other_niche}


def test_archive_rejects_duplicate_ids_and_requires_eligible_parent() -> None:
    archive = MAPElitesArchive(lane=AssuranceLane.FORMAL)
    assert not archive.add(candidate("bad"), evidence(1.1, status=SymbolicStatus.UNKNOWN))
    assert archive.add(candidate("ok"), evidence(1.0))
    with pytest.raises(ValueError, match="duplicate"):
        archive.add(candidate("ok"), evidence(1.2))
    with pytest.raises(LookupError, match="no eligible"):
        MAPElitesArchive(lane=AssuranceLane.EMPIRICAL).select_parent()
