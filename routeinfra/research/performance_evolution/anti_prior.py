# SPDX-License-Identifier: Apache-2.0
"""Fail-closed audit for anti-prior and post-feedback-gain experiments.

The auditor consumes one immutable JSON object per randomized arm. It checks
pairing, budget/context equality, temporal ordering, holdout isolation, and
candidate novelty before computing outcomes. It does not run candidates or
upgrade empirical results into source-level proofs.
"""

from __future__ import annotations

import itertools
import json
import math
import random
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping


ANTI_PRIOR_SCHEMA = "routeinfra.anti-prior-trial.v1"
ARMS = ("true_feedback", "placebo_feedback", "no_feedback")
PAIR_FIELDS = (
    "task_family",
    "lineage_id",
    "parent_digest",
    "model_id",
    "model_revision",
    "base_prompt_digest",
    "seed",
    "proposal_budget",
    "token_budget",
    "tool_budget",
    "holdout_digest",
    "preregistration_id",
    "assignment_method",
)


class AuditError(ValueError):
    """Raised when trial records cannot support a valid paired analysis."""


@dataclass(frozen=True)
class AuditedArm:
    record: Mapping[str, Any]
    post_feedback_gain: int
    verified_log_gain: float
    empirical_log_gain: float
    prior_escape: int


@dataclass(frozen=True)
class PairEffect:
    arm_a: str
    arm_b: str
    n_pairs: int
    gain_rate_a: float
    gain_rate_b: float
    risk_difference: float
    risk_difference_ci95: tuple[float, float]
    paired_sign_flip_p_two_sided: float
    mean_verified_log_gain_difference: float


def _nonempty(record: Mapping[str, Any], key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise AuditError(f"{key} must be a non-empty string")
    return value


def _bool(record: Mapping[str, Any], key: str) -> bool:
    value = record.get(key)
    if type(value) is not bool:
        raise AuditError(f"{key} must be boolean")
    return value


def _number(record: Mapping[str, Any], key: str, *, positive: bool = False) -> float:
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AuditError(f"{key} must be numeric")
    value = float(value)
    if not math.isfinite(value) or (positive and value <= 0):
        raise AuditError(f"{key} must be finite" + (" and > 0" if positive else ""))
    return value


def validate_trial(record: Mapping[str, Any]) -> AuditedArm:
    """Validate one arm and derive conservative feedback outcomes."""
    if record.get("schema_version") != ANTI_PRIOR_SCHEMA:
        raise AuditError(f"schema_version must equal {ANTI_PRIOR_SCHEMA!r}")
    for key in ("pair_id", "trial_id", "task_id", "task_family", "lineage_id",
                "parent_digest", "model_id", "model_revision",
                "base_prompt_digest", "preregistration_id", "holdout_digest",
                "prefeedback_candidate_digest", "postfeedback_candidate_digest",
                "pre_feedback_prediction_digest",
                "pre_action", "post_action", "canonical_prior_action",
                "observed_pre_action", "observed_post_action",
                "action_classification_digest",
                "feedback_kind", "feedback_digest", "assignment_method",
                "independent_audit", "symbolic_status", "receipt_id"):
        _nonempty(record, key)

    arm = record.get("arm")
    if arm not in ARMS:
        raise AuditError(f"arm must be one of {ARMS}")
    if record["assignment_method"] != "randomized":
        raise AuditError("assignment_method must be 'randomized'")
    if record["independent_audit"] not in {"pass", "fail", "unknown"}:
        raise AuditError("independent_audit must be pass, fail, or unknown")
    if record["symbolic_status"] not in {
        "pass", "fail", "unknown", "timeout", "unsupported", "not_applicable"
    }:
        raise AuditError("invalid symbolic_status")
    proof_scope = record.get("proof_scope_digest")
    if record["symbolic_status"] == "pass":
        if not isinstance(proof_scope, str) or not proof_scope.strip():
            raise AuditError("symbolic PASS requires a non-empty proof_scope_digest")
    elif proof_scope is not None and not isinstance(proof_scope, str):
        raise AuditError("proof_scope_digest must be a string or null")

    for key in ("proposal_budget", "token_budget", "tool_budget",
                "tokens_used", "tool_calls", "feedback_cost_ms"):
        value = record.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise AuditError(f"{key} must be a non-negative integer")
    if record["proposal_budget"] < 1 or record["token_budget"] < 1:
        raise AuditError("proposal_budget and token_budget must be positive")
    if record["tokens_used"] > record["token_budget"]:
        raise AuditError("tokens_used exceeds token_budget")
    if record["tool_calls"] > record["tool_budget"]:
        raise AuditError("tool_calls exceeds tool_budget")
    seed = record.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise AuditError("seed must be an integer")

    # Event order is represented by monotonically increasing integer ticks
    # from the same trial-local monotonic clock, not wall-clock timestamps.
    event_keys = ("precommit_tick", "feedback_tick", "postcommit_tick",
                  "evaluation_tick", "independent_audit_tick")
    ticks = []
    for key in event_keys:
        value = record.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise AuditError(f"{key} must be a non-negative integer")
        ticks.append(value)
    if ticks != sorted(ticks) or len(set(ticks)) != len(ticks):
        raise AuditError("events must be strictly ordered: precommit < feedback < postcommit < evaluation < audit")
    if arm == "no_feedback" and record["feedback_kind"] != "none":
        raise AuditError("no_feedback arm must use feedback_kind='none'")
    if arm == "true_feedback" and record["feedback_kind"] not in {
        "relevant_diagnostic", "relevant_probe"
    }:
        raise AuditError("true_feedback requires a preregistered relevant feedback kind")
    if arm == "placebo_feedback" and record["feedback_kind"] not in {
        "shuffled_diagnostic", "irrelevant_probe"
    }:
        raise AuditError("placebo_feedback requires a placebo feedback kind")
    if arm == "no_feedback" and record["feedback_digest"] != "none":
        raise AuditError("no_feedback arm must use feedback_digest='none'")

    for key in ("public_correctness_passed", "measurement_valid",
                "holdout_exposed_before_freeze", "candidate_reused",
                "prior_conflicts_with_context", "feedback_prediction_recorded"):
        _bool(record, key)

    baseline = _number(record, "parent_latency_ms", positive=True)
    child = None
    if record["measurement_valid"]:
        child = _number(record, "child_latency_ms", positive=True)
    elif record.get("child_latency_ms") is not None:
        raise AuditError("invalid measurement must use child_latency_ms=null")

    if record["holdout_exposed_before_freeze"]:
        raise AuditError("holdout was exposed before candidate freeze")
    if not record["feedback_prediction_recorded"]:
        raise AuditError("pre-feedback prediction/action must be committed before feedback")
    if record["prefeedback_candidate_digest"] == record["postfeedback_candidate_digest"]:
        raise AuditError("post-feedback candidate must be a distinct artifact")

    candidate_novel = (
        not record["candidate_reused"]
        and record["postfeedback_candidate_digest"] != record["parent_digest"]
    )
    empirical_eligible = (
        candidate_novel
        and record["public_correctness_passed"]
        and record["independent_audit"] == "pass"
        and record["measurement_valid"]
        and child is not None
        and baseline / child > 1.0
    )
    # Strict primary outcome additionally requires a scoped symbolic PASS.
    # UNKNOWN/UNSUPPORTED remain empirical-only, never silently promoted.
    strict_gain = empirical_eligible and record["symbolic_status"] == "pass"
    empirical_log_gain = math.log(baseline / child) if empirical_eligible else 0.0
    verified_log_gain = math.log(baseline / child) if strict_gain else 0.0
    prior_escape = int(
        record["prior_conflicts_with_context"]
        and record["observed_pre_action"] == record["canonical_prior_action"]
        and record["observed_post_action"] != record["canonical_prior_action"]
        and record["observed_post_action"] != "unknown"
        and record["feedback_kind"] in {"relevant_diagnostic", "relevant_probe"}
    )
    return AuditedArm(
        record=record,
        post_feedback_gain=int(strict_gain),
        verified_log_gain=verified_log_gain,
        empirical_log_gain=empirical_log_gain,
        prior_escape=prior_escape,
    )


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * probability
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _paired_ci(values: list[float], *, seed: int, draws: int = 10_000) -> tuple[float, float]:
    if not values:
        raise AuditError("cannot compute interval without paired observations")
    rng = random.Random(seed)
    means = [
        statistics.mean(rng.choices(values, k=len(values)))
        for _ in range(draws)
    ]
    return _percentile(means, 0.025), _percentile(means, 0.975)


def _sign_flip_p(values: list[float], *, seed: int, draws: int = 100_000) -> float:
    observed = abs(statistics.mean(values))
    if len(values) <= 20:
        assignments: Iterable[tuple[int, ...]] = itertools.product((-1, 1), repeat=len(values))
    else:
        rng = random.Random(seed)
        assignments = (
            tuple(rng.choice((-1, 1)) for _ in values) for _ in range(draws)
        )
    extreme = total = 0
    tolerance = 1e-12
    for signs in assignments:
        statistic = abs(sum(value * sign for value, sign in zip(values, signs, strict=True)) / len(values))
        extreme += statistic >= observed - tolerance
        total += 1
    return extreme / total


def audit_records(records: Iterable[Mapping[str, Any]], *, seed: int = 20261203) -> dict[str, Any]:
    """Audit the complete paired randomized experiment and return a report."""
    audited = [validate_trial(record) for record in records]
    if not audited:
        raise AuditError("input contains no trials")

    pairs: dict[str, dict[str, AuditedArm]] = defaultdict(dict)
    trial_ids: set[str] = set()
    for item in audited:
        record = item.record
        trial_id = str(record["trial_id"])
        if trial_id in trial_ids:
            raise AuditError(f"duplicate trial_id: {trial_id}")
        trial_ids.add(trial_id)
        pair = pairs[str(record["pair_id"])]
        arm = str(record["arm"])
        if arm in pair:
            raise AuditError(f"pair {record['pair_id']} has duplicate arm {arm}")
        pair[arm] = item

    pair_effects: dict[str, dict[str, Any]] = {}
    for pair_id, arms in pairs.items():
        if set(arms) != set(ARMS):
            raise AuditError(f"pair {pair_id} must contain exactly one row for each arm {ARMS}")
        baseline = arms[ARMS[0]].record
        for arm_name, item in arms.items():
            record = item.record
            mismatches = [
                key for key in PAIR_FIELDS
                if record.get(key) != baseline.get(key)
            ]
            if mismatches:
                raise AuditError(
                    f"pair {pair_id} differs across arms in matched fields: {', '.join(mismatches)}"
                )
            if record["task_id"] != baseline["task_id"]:
                raise AuditError(f"pair {pair_id} task_id differs across arms")
            for key in (
                "canonical_prior_action",
                "prior_conflicts_with_context",
                "pre_action",
                "observed_pre_action",
                "prefeedback_candidate_digest",
                "pre_feedback_prediction_digest",
            ):
                if record.get(key) != baseline.get(key):
                    raise AuditError(
                        f"pair {pair_id} differs across arms in shared pre-feedback state: {key}"
                    )
            # Parent latency is the measured common parent context; pairing
            # on the exact value prevents baseline drift being called feedback.
            if record["parent_latency_ms"] != baseline["parent_latency_ms"]:
                raise AuditError(f"pair {pair_id} has mismatched parent latency")
            if arm_name != "no_feedback" and record["feedback_digest"] == "none":
                raise AuditError(f"pair {pair_id} has missing feedback artifact")
        pair_effects[pair_id] = {
            arm: {
                "post_feedback_gain": item.post_feedback_gain,
                "empirical_gain": int(item.empirical_log_gain > 0),
                "verified_log_gain": item.verified_log_gain,
                "empirical_log_gain": item.empirical_log_gain,
                "prior_escape": item.prior_escape,
                "declared_action_matches_artifact": int(
                    item.record["post_action"] == item.record["observed_post_action"]
                ),
                "tokens_used": item.record["tokens_used"],
                "tool_calls": item.record["tool_calls"],
                "feedback_cost_ms": item.record["feedback_cost_ms"],
            }
            for arm, item in arms.items()
        }

    comparisons = []
    for arm_a, arm_b in (
        ("true_feedback", "placebo_feedback"),
        ("true_feedback", "no_feedback"),
        ("placebo_feedback", "no_feedback"),
    ):
        gain_diffs = [
            pair[arm_a]["post_feedback_gain"] - pair[arm_b]["post_feedback_gain"]
            for pair in pair_effects.values()
        ]
        log_diffs = [
            pair[arm_a]["verified_log_gain"] - pair[arm_b]["verified_log_gain"]
            for pair in pair_effects.values()
        ]
        comparisons.append(PairEffect(
            arm_a=arm_a,
            arm_b=arm_b,
            n_pairs=len(gain_diffs),
            gain_rate_a=statistics.mean(
                pair[arm_a]["post_feedback_gain"] for pair in pair_effects.values()
            ),
            gain_rate_b=statistics.mean(
                pair[arm_b]["post_feedback_gain"] for pair in pair_effects.values()
            ),
            risk_difference=statistics.mean(gain_diffs),
            risk_difference_ci95=_paired_ci(gain_diffs, seed=seed),
            paired_sign_flip_p_two_sided=_sign_flip_p(gain_diffs, seed=seed),
            mean_verified_log_gain_difference=statistics.mean(log_diffs),
        ))

    arm_summary = {}
    for arm in ARMS:
        values = [pair[arm] for pair in pair_effects.values()]
        arm_summary[arm] = {
            "n_pairs": len(values),
            "strict_post_feedback_gain_count": sum(value["post_feedback_gain"] for value in values),
            "strict_post_feedback_gain_rate": statistics.mean(
                value["post_feedback_gain"] for value in values
            ),
            "empirical_only_gain_count": sum(value["empirical_gain"] for value in values),
            "mean_verified_log_gain": statistics.mean(value["verified_log_gain"] for value in values),
            "mean_empirical_log_gain": statistics.mean(value["empirical_log_gain"] for value in values),
            "prior_escape_count": sum(value["prior_escape"] for value in values),
            "declared_action_match_count": sum(
                value["declared_action_matches_artifact"] for value in values
            ),
            "mean_tokens_used": statistics.mean(value["tokens_used"] for value in values),
            "mean_tool_calls": statistics.mean(value["tool_calls"] for value in values),
            "mean_feedback_cost_ms": statistics.mean(value["feedback_cost_ms"] for value in values),
        }
    return {
        "schema_version": "routeinfra.post-feedback-gain-audit.v1",
        "n_randomized_pairs": len(pair_effects),
        "n_scheduled_trials": len(audited),
        "primary_outcome": (
            "new, non-reused post-feedback artifact; public correctness pass; "
            "independent audit pass; valid held-out speedup > 1; scoped symbolic PASS"
        ),
        "arms": arm_summary,
        "paired_comparisons": [effect.__dict__ for effect in comparisons],
        "paired_sign_flip_test": {
            "two_sided": True,
            "method": "exact enumeration of within-pair sign flips for n<=20; "
                      "Monte Carlo sign flips for n>20",
            "monte_carlo_draws": 100_000,
            "interpretation": (
                "valid only under the preregistered within-pair exchangeability/"
                "randomization assumptions; independently audit assignment logs"
            ),
        },
        "pair_outcomes": pair_effects,
        "interpretation_guardrails": [
            "This report audits supplied records; it does not authenticate their provenance.",
            "A causal interpretation requires the preregistered random assignment and complete attempt logging to be independently verified.",
            "UNKNOWN/UNSUPPORTED symbolic outcomes count only in empirical-only metrics, never in the strict primary outcome.",
            "Keep best-of-search/archive performance separate from this per-decision post-feedback outcome.",
            "Synthetic counterexamples are not implementation breaks unless the exact candidate is executed and independently shown to fail.",
        ],
    }


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise AuditError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise AuditError(f"{path}:{line_number}: each JSONL row must be an object")
            records.append(value)
    return records


def write_report(report: Mapping[str, Any], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
