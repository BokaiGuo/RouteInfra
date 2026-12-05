import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_cuda_probe_price_sweep import break_even, evaluate_action  # noqa: E402


def test_break_even_is_strict_and_in_whole_invocations():
    assert break_even(0.001, 10) == 101
    assert break_even(1, 0) is None


def test_price_changes_payback_but_not_measured_cost():
    candidate = (3, 32)
    outcomes = {candidate: {
        "guaranteed_fraction": 0.15, "point_fraction": 0.16,
        "benchmark_seconds": 0.01, "conservative_saved_us": 10,
    }}
    action = {"kind": "probe", "candidate": candidate}
    cheap = evaluate_action(action, outcomes, 0.05, 0.02)
    expensive = evaluate_action(action, outcomes, 0.20, 0.02)
    assert cheap["profitable"] and not expensive["profitable"]
    assert expensive["net_fraction"] == pytest.approx(-0.04)
    assert expensive["with_model_break_even_calls"] == cheap["with_model_break_even_calls"]
    assert expensive["with_model_break_even_calls"] > expensive["benchmark_only_break_even_calls"]
    assert evaluate_action({"kind": "stop"}, outcomes, 0.05, 0.02)["missed_by_stop"]
    assert evaluate_action({"kind": "stop"}, outcomes, 0.20, 0.02)["safe_stop"]
