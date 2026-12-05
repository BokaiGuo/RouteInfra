# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest

from routeinfra.research.performance_evolution import (
    AssuranceLane,
    Candidate,
    ChangeFactor,
    EvaluationFunnel,
    FunnelPolicy,
    InvocationPolicy,
    OperatorBinding,
    OperatorChangeReceipt,
    OperatorSpec,
    OperatorVariant,
    Stage,
    StageResult,
    StageStatus,
    make_numerical_receipt,
    receipt_from_mapping,
    validate_operator_change,
)


def _contract():
    spec = OperatorSpec(
        spec_id="attention.sdpa",
        version="1",
        semantic_digest="sha256:semantic",
        input_contract_digest="sha256:inputs",
        output_contract_digest="sha256:outputs",
        atol=0.003,
        rtol=0.003,
    )
    flash = OperatorVariant("flash", spec.spec_id, spec.digest, "sha256:flash")
    cudnn = OperatorVariant("cudnn", spec.spec_id, spec.digest, "sha256:cudnn")
    parent = OperatorBinding.bind(
        spec, flash, InvocationPolicy("eager", "request_local")
    )
    candidate = OperatorBinding.bind(
        spec, cudnn, InvocationPolicy("eager", "request_local")
    )
    validation = make_numerical_receipt(
        spec=spec,
        candidate=candidate,
        candidate_artifact_digest="sha256:artifact",
        passed=True,
        max_abs_error=0.001,
        max_rel_error=0.002,
        validation_digest="sha256:validation",
    )
    receipt = OperatorChangeReceipt(
        change_id="change-1",
        parent=parent,
        candidate=candidate,
        declared_factors=(ChangeFactor.OPERATOR_VARIANT,),
        numerical_validation=validation,
        measurement_receipt_digest="sha256:measurement",
        cost_receipt_digest="sha256:cost",
        probe_cost_s=0.01,
        capture_cost_s=0.0,
        confirmation_cost_s=0.02,
        failure_cost_s=0.0,
    )
    return spec, receipt


def test_operator_variant_swap_passes_same_semantics_and_policy_gate():
    spec, receipt = _contract()
    decision = validate_operator_change(receipt, spec)
    assert decision.passed
    assert decision.actual_factors == (ChangeFactor.OPERATOR_VARIANT,)


def test_change_receipt_round_trips_through_public_mapping_contract():
    _, receipt = _contract()
    assert receipt_from_mapping(receipt.to_record()) == receipt


def test_gate_rejects_undeclared_combined_change_and_changed_semantics():
    spec, receipt = _contract()
    parent = receipt.parent
    changed = OperatorBinding(
        parent.spec_id,
        "sha256:different-spec",
        "cudnn",
        "sha256:cudnn",
        InvocationPolicy("cuda_graph", "resident", graph_digest="sha256:graph"),
    )
    altered = OperatorChangeReceipt(
        **{
            **receipt.__dict__,
            "candidate": changed,
            "numerical_validation": receipt.numerical_validation,
        }
    )
    decision = validate_operator_change(altered, spec)
    assert not decision.passed
    assert "OPERATOR_SEMANTICS_CHANGED" in decision.rejection_codes
    assert "DECLARED_FACTORS_DO_NOT_MATCH_DIFF" in decision.rejection_codes


class _Adapter:
    def __init__(self, stage, calls):
        self.stage = stage
        self.calls = calls

    def run(self, candidate):
        self.calls.append(self.stage)
        kwargs = {"speedup": 1.1} if self.stage is Stage.HARDWARE else {}
        if self.stage is Stage.SYMBOLIC:
            kwargs["proof_scope_digest"] = "sha256:proof"
        return StageResult(self.stage, StageStatus.PASS, **kwargs)


def test_failed_operator_gate_is_bound_to_receipt_and_blocks_all_expensive_stages():
    spec, receipt = _contract()
    # A failed numerical receipt must stop before build/correctness/profiling.
    failed_validation = make_numerical_receipt(
        spec=spec,
        candidate=receipt.candidate,
        candidate_artifact_digest="sha256:artifact",
        passed=False,
        max_abs_error=0.1,
        max_rel_error=0.1,
        validation_digest="sha256:failed-validation",
    )
    failed = OperatorChangeReceipt(
        **{**receipt.__dict__, "numerical_validation": failed_validation}
    )
    calls = []
    adapters = {
        stage: _Adapter(stage, calls)
        for stage in (
            Stage.BUILD, Stage.CORRECTNESS, Stage.SYMBOLIC,
            Stage.HARDWARE, Stage.INTEGRATION,
        )
    }
    funnel = EvaluationFunnel(
        policy=FunnelPolicy(AssuranceLane.FORMAL),
        build=adapters[Stage.BUILD],
        correctness=adapters[Stage.CORRECTNESS],
        symbolic=adapters[Stage.SYMBOLIC],
        hardware=adapters[Stage.HARDWARE],
        integration=adapters[Stage.INTEGRATION],
        operator_spec=spec,
    )
    result = funnel.evaluate(Candidate(
        "candidate", "sha256:artifact", (0,), operator_change_receipt=failed
    ))
    assert calls == []
    assert not result.evidence.measurement_valid
    assert "NUMERICAL_VALIDATION_FAILED" in result.diagnostic_card["operator_gate"]["rejection_codes"]
    assert result.diagnostic_card["operator_change_receipt"]["change_id"] == "change-1"


def test_valid_operator_change_runs_funnel_and_adds_gate_phase():
    spec, receipt = _contract()
    calls = []
    adapters = {
        stage: _Adapter(stage, calls)
        for stage in (
            Stage.BUILD, Stage.CORRECTNESS, Stage.SYMBOLIC,
            Stage.HARDWARE, Stage.INTEGRATION,
        )
    }
    funnel = EvaluationFunnel(
        policy=FunnelPolicy(AssuranceLane.FORMAL),
        build=adapters[Stage.BUILD],
        correctness=adapters[Stage.CORRECTNESS],
        symbolic=adapters[Stage.SYMBOLIC],
        hardware=adapters[Stage.HARDWARE],
        integration=adapters[Stage.INTEGRATION],
        operator_spec=spec,
    )
    result = funnel.evaluate(Candidate(
        "candidate", "sha256:artifact", (0,), operator_change_receipt=receipt
    ))
    assert result.evidence.eligible_for_archive
    assert calls == [
        Stage.BUILD, Stage.CORRECTNESS, Stage.SYMBOLIC,
        Stage.HARDWARE, Stage.INTEGRATION,
    ]
    assert result.phases[0].value == "operator_contract_gate"
    assert result.diagnostic_card["operator_gate"]["passed"] is True


def test_numerical_receipt_is_bound_to_candidate_binding():
    spec, receipt = _contract()
    wrong = make_numerical_receipt(
        spec=spec,
        candidate=receipt.parent,
        candidate_artifact_digest="sha256:artifact",
        passed=True,
        max_abs_error=0.0,
        max_rel_error=0.0,
        validation_digest="sha256:wrong-binding",
    )
    bad = OperatorChangeReceipt(
        **{**receipt.__dict__, "numerical_validation": wrong}
    )
    decision = validate_operator_change(bad, spec)
    assert "VALIDATION_BINDING_MISMATCH" in decision.rejection_codes


def test_numerical_receipt_is_bound_to_candidate_artifact_digest():
    spec, receipt = _contract()
    decision = validate_operator_change(
        receipt, spec, candidate_artifact_digest="sha256:other-artifact"
    )
    assert "CANDIDATE_ARTIFACT_MISMATCH" in decision.rejection_codes


def test_spec_rejects_invalid_tolerances():
    with pytest.raises(ValueError, match="tolerances"):
        OperatorSpec("x", "1", "s", "i", "o", -1.0, 0.0)
