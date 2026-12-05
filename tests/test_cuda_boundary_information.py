import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_cuda_boundary_information import (  # noqa: E402
    BUDGET_S, card, choose_prior, choose_short, score, with_budget,
)


def receipt(size=100, lower=1.8):
    return {"effect": {"size": size, "parent_median_us": 20, "probe_median_us": 10,
                       "lower95": lower, "upper95": 2.1, "speedup": 2},
            "wall_s": 0.1}


def test_prior_confirmation_cost_and_technical_gate():
    candidate = (3, 32)
    assert choose_prior({candidate: card([receipt()], 100, 20_000)}) == candidate
    assert choose_prior({candidate: card([receipt()], 200, 20_000)}) is None
    assert choose_prior({candidate: card([receipt(lower=1)], 100, 20_000)}) is None


def test_short_probe_needs_positive_projected_net_and_technical_gain():
    assert not choose_short(receipt(), 10_000, 0.1)
    assert not choose_short(receipt(lower=1), 20_000, 0.1)
    assert choose_short(receipt(), 20_000, 0.1)


def test_stop_and_late_answers_are_distinct():
    base = (3, 32)
    assert with_budget(None, BUDGET_S, base) is None
    assert with_budget(None, BUDGET_S + 0.001, base) == base
    assert with_budget(None, 0.1, base, valid=False) == base


def test_charges_acquisition_even_when_decision_stops_or_fails():
    c = (3, 32)
    outcomes = {c: receipt()}
    assert score(None, 0.05, outcomes, 20_000)["net_s"] == -0.05
    assert score(None, 0.05, outcomes, 20_000)["missed"]
    assert score(c, 0.05, outcomes, 20_000)["net_s"] == pytest.approx(0.05)
    rejected = score(c, 0.05, {c: receipt(lower=1)}, 20_000)
    assert rejected["net_s"] == pytest.approx(-0.15)
    assert rejected["unprofitable_confirmation"]
