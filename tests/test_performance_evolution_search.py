# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from routeinfra.research.performance_evolution import (
    AssuranceLane,
    Candidate,
    Diagnosis,
    Evidence,
    Evaluation,
    MAPElitesArchive,
    PerformanceEvolution,
    SearchPhase,
    SymbolicStatus,
)


class OneStepAgent:
    def diagnose(self, parent, parent_card, failure_memory):
        assert parent_card == {"runtime_ms": 10}
        return Diagnosis("memory-bound", "try a distinct layout", failure_memory)

    def propose(self, parent, diagnosis):
        return Candidate(
            "child",
            "sha256:child",
            (1, 0),
            parent_id=parent.candidate_id,
            hypothesis=diagnosis.hypothesis,
        )


class OneStepEvaluator:
    def evaluate(self, candidate):
        assert candidate.candidate_id == "child"
        return Evaluation(
            Evidence(
                lane=AssuranceLane.FORMAL,
                symbolic_status=SymbolicStatus.PASS,
                correctness_passed=True,
                measurement_valid=True,
                speedup=1.2,
                receipt_id="child-receipt",
                proof_scope_digest="scope-child",
            ),
            {"runtime_ms": 8.3},
        )


def test_search_runs_parent_diagnose_patch_evaluate_archive_loop() -> None:
    archive = MAPElitesArchive(lane=AssuranceLane.FORMAL, exploration=0)
    loop = PerformanceEvolution(
        archive=archive,
        agent=OneStepAgent(),
        evaluator=OneStepEvaluator(),
    )
    seed = Candidate("seed", "sha256:seed", (0, 0))
    seed_result = Evaluation(
        Evidence(
            lane=AssuranceLane.FORMAL,
            symbolic_status=SymbolicStatus.PASS,
            correctness_passed=True,
            measurement_valid=True,
            speedup=1.0,
            receipt_id="seed-receipt",
            proof_scope_digest="scope-seed",
        ),
        {"runtime_ms": 10},
    )

    result = loop.run(seed=seed, seed_evaluation=seed_result, budget=1)

    assert result.best_candidate.candidate_id == "child"
    assert len(result.trials) == 1
    assert result.trials[0].retained
    assert result.trials[0].phases == (
        SearchPhase.SELECT_PARENT,
        SearchPhase.DIAGNOSE,
        SearchPhase.PATCH,
        SearchPhase.EVALUATE,
        SearchPhase.ARCHIVE_UPDATE,
    )


def test_search_rejects_seed_without_eligible_evidence() -> None:
    loop = PerformanceEvolution(
        archive=MAPElitesArchive(lane=AssuranceLane.FORMAL),
        agent=OneStepAgent(),
        evaluator=OneStepEvaluator(),
    )
    seed = Candidate("seed", "sha256:seed", (0, 0))
    rejected = Evaluation(
        Evidence(
            lane=AssuranceLane.FORMAL,
            symbolic_status=SymbolicStatus.UNKNOWN,
            correctness_passed=True,
            measurement_valid=True,
            speedup=1.0,
            receipt_id="unknown-receipt",
        ),
        {},
    )

    try:
        loop.run(seed=seed, seed_evaluation=rejected, budget=0)
    except ValueError as exc:
        assert "seed must pass" in str(exc)
    else:
        raise AssertionError("unknown symbolic status must not seed formal search")
