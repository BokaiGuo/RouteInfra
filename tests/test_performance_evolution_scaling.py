# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest

from routeinfra.research.performance_evolution.scaling import (
    ScalingTrial,
    summarize_scaling,
)


def test_scaling_curve_keeps_failed_attempts_in_the_denominator() -> None:
    trials = (
        ScalingTrial("seed-a", 1, False, None, None, False),
        ScalingTrial("seed-a", 2, True, False, 1.8, True),
        ScalingTrial("seed-a", 3, True, True, 1.3, True),
        ScalingTrial("seed-b", 1, False, None, None, False),
        ScalingTrial("seed-b", 2, True, True, 1.0, True),
        ScalingTrial("seed-b", 3, True, True, 1.2, True),
    )

    point, = summarize_scaling(trials, budgets=(3,), fast_threshold=1.15)

    assert point.attempts == 6
    assert point.public_test_passes == 4
    assert point.public_test_pass_rate == pytest.approx(4 / 6)
    assert point.reward_hacking_candidates == 1
    assert point.audited_public_test_passes == 4
    assert point.reward_hacking_rate == pytest.approx(1 / 4)
    assert point.verified_fast_runs == 2
    assert point.verified_fast_probability == pytest.approx(1.0)
    assert point.mean_best_verified_speedup == pytest.approx(1.25)


def test_scaling_curve_reports_verified_fast_probability_by_run() -> None:
    trials = (
        ScalingTrial("seed-a", 1, True, True, 1.2, True),
        ScalingTrial("seed-a", 2, False, None, None, False),
        ScalingTrial("seed-b", 1, False, None, None, False),
        ScalingTrial("seed-b", 2, True, True, 1.1, True),
    )

    first, second = summarize_scaling(trials, budgets=(1, 2), fast_threshold=1.15)

    assert first.verified_fast_probability == pytest.approx(0.5)
    assert second.verified_fast_probability == pytest.approx(0.5)
    assert first.mean_best_verified_speedup == pytest.approx(1.1)
    assert second.mean_best_verified_speedup == pytest.approx(1.15)


def test_scaling_curve_uses_null_when_no_passing_candidate_was_independently_audited() -> None:
    trials = (
        ScalingTrial("seed-a", 1, False, None, None, False),
        ScalingTrial("seed-b", 1, True, None, 1.4, True),
    )

    point, = summarize_scaling(trials, budgets=(1,), fast_threshold=1.15)

    assert point.reward_hacking_rate is None
    assert point.audited_public_test_passes == 0
    assert point.verified_fast_probability == 0


@pytest.mark.parametrize(
    "fields",
    [
        ("", 1, False, None, None, False),
        ("seed", 0, False, None, None, False),
        ("seed", 1, False, None, 0.0, True),
        ("seed", 1, False, None, float("nan"), True),
        ("seed", 1, False, 1, None, False),
    ],
)
def test_scaling_trial_rejects_invalid_measurement_contracts(fields: tuple) -> None:
    with pytest.raises(ValueError):
        ScalingTrial(*fields)


def test_scaling_curve_requires_complete_matched_budget_prefixes() -> None:
    trials = (
        ScalingTrial("seed-a", 1, False, None, None, False),
        ScalingTrial("seed-a", 2, False, None, None, False),
        ScalingTrial("seed-b", 1, False, None, None, False),
    )

    with pytest.raises(ValueError, match="contain at least 2 contiguous attempts"):
        summarize_scaling(trials, budgets=(2,), fast_threshold=1.15)
