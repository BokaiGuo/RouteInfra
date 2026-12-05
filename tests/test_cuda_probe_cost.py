import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_cuda_probe_cost import classify, guaranteed_savings, score  # noqa: E402


def test_cost_conversion_and_rank_miss():
    def effects(low, high):
        return [{"lower95": low, "upper95": high}] * 2

    assert guaranteed_savings(effects(1.25, 1.3)) == pytest.approx(0.20)
    assert classify([effects(1.15, 1.18), effects(1.5, 1.6)]) == "ranking_miss"
    assert classify([effects(1.15, 1.18), effects(1.2, 1.3)]) == "inconclusive"
    assert classify([effects(1.5, 1.6), effects(1.15, 1.18)]) == "ranking_hit"
    assert classify([effects(1.15, 1.18)] * 2) == "no_payback"


def test_technical_win_can_still_be_costly_and_stop_can_miss():
    a, b = (1, 64), (2, 128)
    outcomes = {
        a: {"technical_win": True, "profitable": False, "gross_savings": 0.12},
        b: {"technical_win": True, "profitable": True, "gross_savings": 0.45},
    }
    result = score({"kind": "probe", "candidate": a}, outcomes)
    assert result["technical_win"] and not result["profitable"]
    assert result["net_utility"] == pytest.approx(-0.08)
    assert score({"kind": "stop"}, outcomes)["missed_by_stop"]
    assert score({"kind": "stop"}, {a: outcomes[a]})["saved_without_miss"]
    invalid = score({"kind": "invalid"}, outcomes)
    assert not invalid["stops"] and not invalid["valid"]
