# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy

import pytest

from routeinfra.research.performance_evolution.anti_prior import (
    ANTI_PRIOR_SCHEMA,
    AuditError,
    audit_records,
    validate_trial,
)


def _row(pair: int, arm: str) -> dict[str, object]:
    feedback = {
        "true_feedback": ("relevant_diagnostic", f"diagnostic-{pair}"),
        "placebo_feedback": ("shuffled_diagnostic", f"placebo-{pair}"),
        "no_feedback": ("none", "none"),
    }[arm]
    improved = arm == "true_feedback" and pair % 2 == 0
    return {
        "schema_version": ANTI_PRIOR_SCHEMA,
        "pair_id": f"pair-{pair}",
        "trial_id": f"trial-{pair}-{arm}",
        "arm": arm,
        "task_id": f"task-{pair}",
        "task_family": "gemm",
        "lineage_id": f"lineage-{pair}",
        "parent_digest": f"parent-{pair}",
        "model_id": "model-x",
        "model_revision": "rev-1",
        "base_prompt_digest": "prompt-hash",
        "seed": pair,
        "proposal_budget": 1,
        "token_budget": 1000,
        "tool_budget": 2,
        "tokens_used": 800,
        "tool_calls": 1,
        "feedback_cost_ms": 100 if arm != "no_feedback" else 0,
        "preregistration_id": "prereg-1",
        "assignment_method": "randomized",
        "holdout_digest": f"holdout-{pair}",
        "prefeedback_candidate_digest": f"pre-{pair}",
        "postfeedback_candidate_digest": f"child-{pair}-{arm}",
        "pre_feedback_prediction_digest": f"prediction-{pair}",
        "pre_action": "row_major",
        "post_action": "column_major" if improved else "row_major",
        "observed_pre_action": "row_major",
        "observed_post_action": "column_major" if improved else "row_major",
        "action_classification_digest": f"actions-{pair}-{arm}",
        "canonical_prior_action": "row_major",
        "prior_conflicts_with_context": True,
        "feedback_kind": feedback[0],
        "feedback_digest": feedback[1],
        "feedback_prediction_recorded": True,
        "precommit_tick": 1,
        "feedback_tick": 2,
        "postcommit_tick": 3,
        "evaluation_tick": 4,
        "independent_audit_tick": 5,
        "public_correctness_passed": improved,
        "independent_audit": "pass" if improved else "fail",
        "symbolic_status": "pass" if improved else "unknown",
        "proof_scope_digest": "proof-scope" if improved else None,
        "measurement_valid": True,
        "parent_latency_ms": 10.0,
        "child_latency_ms": 8.0 if improved else 10.0,
        "holdout_exposed_before_freeze": False,
        "candidate_reused": False,
        "receipt_id": f"receipt-{pair}-{arm}",
    }


def test_audit_computes_strict_feedback_gain_and_paired_effect() -> None:
    rows = [_row(pair, arm) for pair in range(4) for arm in (
        "true_feedback", "placebo_feedback", "no_feedback"
    )]
    report = audit_records(rows)
    assert report["n_randomized_pairs"] == 4
    assert report["arms"]["true_feedback"]["strict_post_feedback_gain_count"] == 2
    assert report["arms"]["placebo_feedback"]["strict_post_feedback_gain_count"] == 0
    assert report["arms"]["true_feedback"]["prior_escape_count"] == 2
    assert report["paired_comparisons"][0]["risk_difference"] == 0.5


def test_unknown_symbolic_result_is_empirical_only_not_primary_gain() -> None:
    row = _row(1, "true_feedback")
    row["public_correctness_passed"] = True
    row["independent_audit"] = "pass"
    row["child_latency_ms"] = 8.0
    row["symbolic_status"] = "unknown"
    row["proof_scope_digest"] = None
    result = validate_trial(row)
    assert result.post_feedback_gain == 0
    assert result.empirical_log_gain > 0
    assert result.verified_log_gain == 0


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("holdout_exposed_before_freeze", True, "holdout"),
        ("postcommit_tick", 1, "strictly ordered"),
        ("tokens_used", 1001, "exceeds token_budget"),
        ("feedback_kind", "shuffled_diagnostic", "true_feedback"),
        ("proof_scope_digest", None, "proof_scope_digest"),
    ],
)
def test_audit_rejects_leakage_budget_overrun_and_misclassified_feedback(
    field: str, value: object, message: str
) -> None:
    row = _row(2 if field == "proof_scope_digest" else 3, "true_feedback")
    row[field] = value
    with pytest.raises(AuditError, match=message):
        validate_trial(row)


def test_paired_design_rejects_mismatched_parent_or_missing_arm() -> None:
    rows = [_row(0, arm) for arm in (
        "true_feedback", "placebo_feedback", "no_feedback"
    )]
    altered = copy.deepcopy(rows)
    altered[1]["parent_digest"] = "different-parent"
    with pytest.raises(AuditError, match="matched fields"):
        audit_records(altered)
    with pytest.raises(AuditError, match="exactly one row"):
        audit_records(rows[:2])


def test_reused_parent_or_pre_feedback_candidate_cannot_count_as_gain() -> None:
    row = _row(1, "true_feedback")
    row["postfeedback_candidate_digest"] = row["parent_digest"]
    assert validate_trial(row).post_feedback_gain == 0
    row["postfeedback_candidate_digest"] = row["prefeedback_candidate_digest"]
    with pytest.raises(AuditError, match="distinct artifact"):
        validate_trial(row)
