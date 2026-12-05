# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from routeinfra.research.performance_evolution import (
    AssuranceLane,
    Candidate,
    EvaluationFunnel,
    FunnelPolicy,
    Stage,
    StageResult,
    StageStatus,
    SymbolicStatus,
)


class Adapter:
    def __init__(self, result, calls):
        self.result = result
        self.calls = calls

    def run(self, candidate):
        self.calls.append(self.result.stage)
        return self.result


def stage_result(stage, status=StageStatus.PASS, **kwargs):
    if stage is Stage.SYMBOLIC and status is StageStatus.PASS:
        kwargs.setdefault("proof_scope_digest", "scope")
    if stage is Stage.SYMBOLIC and status is StageStatus.FAIL:
        kwargs.setdefault("counterexample_digest", "cex")
    if stage is Stage.HARDWARE and status is StageStatus.PASS:
        kwargs.setdefault("speedup", 1.1)
    return StageResult(stage=stage, status=status, **kwargs)


def make_funnel(lane, symbolic_status=StageStatus.PASS, integration_status=StageStatus.PASS):
    calls = []
    adapters = {
        stage: Adapter(
            stage_result(
                stage,
                symbolic_status if stage is Stage.SYMBOLIC else
                integration_status if stage is Stage.INTEGRATION else StageStatus.PASS,
            ),
            calls,
        )
        for stage in Stage
    }
    funnel = EvaluationFunnel(
        policy=FunnelPolicy(lane=lane),
        build=adapters[Stage.BUILD],
        correctness=adapters[Stage.CORRECTNESS],
        symbolic=adapters[Stage.SYMBOLIC],
        hardware=adapters[Stage.HARDWARE],
        integration=adapters[Stage.INTEGRATION],
    )
    return funnel, calls


def test_formal_funnel_runs_in_order_and_emits_scoped_evidence():
    funnel, calls = make_funnel(AssuranceLane.FORMAL)

    result = funnel.evaluate(Candidate("c1", "sha256:c1", (0,)))

    assert calls == list(Stage)
    assert result.evidence.eligible_for_archive
    assert result.evidence.symbolic_status is SymbolicStatus.PASS
    assert result.evidence.proof_scope_digest == "scope"
    assert result.evidence.speedup == 1.1
    assert len(result.stage_results) == 5


def test_unknown_symbolic_result_stops_before_hardware_and_cannot_promote():
    funnel, calls = make_funnel(
        AssuranceLane.FORMAL,
        symbolic_status=StageStatus.UNKNOWN,
    )

    result = funnel.evaluate(Candidate("c2", "sha256:c2", (0,)))

    assert calls == [Stage.BUILD, Stage.CORRECTNESS, Stage.SYMBOLIC]
    assert result.evidence.symbolic_status is SymbolicStatus.UNKNOWN
    assert not result.evidence.measurement_valid
    assert not result.evidence.eligible_for_archive


def test_research_diagnostic_runs_symbolic_after_correctness_failure_but_never_profiles():
    calls = []
    adapters = {
        Stage.BUILD: Adapter(stage_result(Stage.BUILD), calls),
        Stage.CORRECTNESS: Adapter(
            stage_result(Stage.CORRECTNESS, StageStatus.FAIL), calls
        ),
        Stage.SYMBOLIC: Adapter(stage_result(Stage.SYMBOLIC), calls),
        Stage.HARDWARE: Adapter(stage_result(Stage.HARDWARE), calls),
        Stage.INTEGRATION: Adapter(stage_result(Stage.INTEGRATION), calls),
    }
    funnel = EvaluationFunnel(
        policy=FunnelPolicy(
            lane=AssuranceLane.FORMAL,
            symbolic_after_correctness_failure=True,
        ),
        build=adapters[Stage.BUILD],
        correctness=adapters[Stage.CORRECTNESS],
        symbolic=adapters[Stage.SYMBOLIC],
        hardware=adapters[Stage.HARDWARE],
        integration=adapters[Stage.INTEGRATION],
    )
    result = funnel.evaluate(Candidate("c-diagnostic", "sha256:diagnostic", (0,)))

    assert calls == [Stage.BUILD, Stage.CORRECTNESS, Stage.SYMBOLIC]
    assert not result.evidence.correctness_passed
    assert not result.evidence.measurement_valid
    assert not result.evidence.eligible_for_archive


def test_empirical_lane_skips_symbolic_oracle_but_runs_other_required_gates():
    funnel, calls = make_funnel(AssuranceLane.EMPIRICAL)

    result = funnel.evaluate(Candidate("c3", "sha256:c3", (0,)))

    assert calls == [Stage.BUILD, Stage.CORRECTNESS, Stage.HARDWARE, Stage.INTEGRATION]
    assert result.evidence.symbolic_status is SymbolicStatus.NOT_APPLICABLE
    assert result.evidence.eligible_for_archive
    assert result.evidence.lane is AssuranceLane.EMPIRICAL


def test_integration_failure_invalidates_candidate_after_measurement():
    funnel, calls = make_funnel(
        AssuranceLane.FORMAL,
        integration_status=StageStatus.FAIL,
    )

    result = funnel.evaluate(Candidate("c4", "sha256:c4", (0,)))

    assert calls == list(Stage)
    assert not result.evidence.measurement_valid
    assert not result.evidence.correctness_passed
    assert not result.evidence.eligible_for_archive
