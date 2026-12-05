# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest

pytest.importorskip("matplotlib")

from routeinfra.research.performance_evolution.figures import (
    figure1_scaling,
    figure2_generations,
    figure3_funnel,
)
from routeinfra.research.performance_evolution.scaling import ScalingTrial


def test_figure1_renders_scaling_and_audit_curves(tmp_path):
    trials = {
        "public-only": [
            ScalingTrial("run-a", 1, True, False, 1.4, True),
            ScalingTrial("run-a", 2, True, True, 1.1, True),
            ScalingTrial("run-b", 1, False, None, None, False),
            ScalingTrial("run-b", 2, True, True, 1.2, True),
        ],
        "dual-oracle": [
            ScalingTrial("run-c", 1, True, True, 1.2, True),
            ScalingTrial("run-c", 2, True, True, 1.3, True),
            ScalingTrial("run-d", 1, False, None, None, False),
            ScalingTrial("run-d", 2, True, True, 1.0, True),
        ],
    }

    output = figure1_scaling(
        trials_by_arm=trials,
        budgets=(1, 2),
        fast_threshold=1.15,
        output=tmp_path / "figure1.png",
    )

    assert output.is_file()
    assert output.stat().st_size > 1000


def test_figure2_renders_generation_generalization(tmp_path):
    output = figure2_generations(
        [
            {"generation": 0, "evaluated": 10, "pass_at_1_successes": 2, "search_ceiling": 1.4},
            {"generation": 1, "evaluated": 10, "pass_at_1_successes": 4, "search_ceiling": 1.8},
        ],
        output=tmp_path / "figure2.png",
    )

    assert output.is_file()


def test_figure3_renders_funnel_yield_and_compute_cost(tmp_path):
    output = figure3_funnel(
        {
            "tiered": {
                "scheduled": 10,
                "correctness_passed": 6,
                "symbolic_passed": 4,
                "independently_verified_fast": 2,
                "wall_time_seconds": 120,
                "device_seconds": 50,
            },
            "flat": {
                "scheduled": 10,
                "correctness_passed": 7,
                "symbolic_passed": 7,
                "independently_verified_fast": 1,
                "wall_time_seconds": 160,
                "device_seconds": 80,
            },
        },
        output=tmp_path / "figure3.png",
    )

    assert output.is_file()
