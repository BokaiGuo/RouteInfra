# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math

from routeinfra.research.performance_evolution.harness import (
    _bootstrap_log_speedup_interval,
    _profile_duration_target,
    _paired_profile_summary,
    _profile_pair_order,
)


def test_null_paired_profile_interval_contains_zero():
    baseline = [1.00, 1.08, 0.94, 1.03, 0.98, 1.05, 0.97, 1.02]
    candidate = [1.01, 1.04, 0.96, 1.02, 0.99, 1.03, 0.99, 1.00]

    summary = _paired_profile_summary(baseline, candidate, seed=17, samples=2_000)

    assert summary["paired_log_speedups"]
    lower, upper = summary["bootstrap_95_log_speedup_ci"]
    assert lower <= 0 <= upper
    assert math.isclose(summary["speedup"], math.exp(summary["median_log_speedup"]))


def test_known_speedup_lower_bound_is_above_preregistered_threshold():
    baseline = [1.52, 1.61, 1.57, 1.59, 1.55, 1.63, 1.58, 1.60]
    candidate = [1.00, 1.02, 1.01, 0.99, 1.00, 1.03, 0.98, 1.01]

    lower, _ = _bootstrap_log_speedup_interval(
        [math.log(b / c) for b, c in zip(baseline, candidate, strict=True)],
        seed=9,
        samples=5_000,
    )

    assert lower > math.log(1.15)


def test_pair_order_is_randomized_but_reproducible_and_balanced():
    first = _profile_pair_order(30, seed=123)
    assert first == _profile_pair_order(30, seed=123)
    assert first != tuple(("baseline", "candidate") for _ in range(30))
    assert sum(order[0] == "baseline" for order in first) == 15


def test_bootstrap_rejects_unpaired_or_invalid_samples():
    try:
        _paired_profile_summary([1.0, 2.0], [1.0], seed=1, samples=100)
    except ValueError as exc:
        assert "same non-zero length" in str(exc)
    else:
        raise AssertionError("unpaired measurements must be rejected")

    try:
        _paired_profile_summary([1.0], [0.0], seed=1, samples=100)
    except ValueError as exc:
        assert "positive finite" in str(exc)
    else:
        raise AssertionError("non-positive timings must be rejected")


def test_profile_duration_doubles_past_startup_and_cpu_quota_periods():
    assert _profile_duration_target(
        minimum=0.125, startup_interval=0.3, cpu_period_seconds=0.1
    ) == 2.0
