import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_cuda_selective_rank import rank_gate  # noqa: E402


def card(gross, low, high, fee=2):
    return {"gross": gross, "gross_low": low, "gross_high": high,
            "cost": 5, "cost_low": 5, "cost_high": 5, "short_max": fee}


def test_rank_acquisition_requires_potential_gain_over_prior_action():
    assert not rank_gate({"a": card(12, 10, 14), "b": card(8, 7, 11)})[1]
    assert rank_gate({"a": card(12, 10, 14), "b": card(8, 7, 13)}) == (
        ("a", "b"), True, 3, 2,
    )


def test_stop_has_zero_floor_and_exact_payback_does_not_buy():
    assert not rank_gate({"a": card(4, 2, 12), "b": card(3, 1, 7)})[1]
    assert rank_gate({"a": card(4, 2, 12), "b": card(3, 1, 8)})[1]


def test_uncertain_leader_alone_cannot_trigger_rank_acquisition():
    assert not rank_gate({"a": card(10, 1, 30), "b": card(4, 3, 5)})[1]
