import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_cuda_diagnostic_probe import choose, forecast, plan  # noqa: E402


A, B = (2, 32), (2, 128)


def projection(gross=0.06, cost=0.04, **changes):
    return {"gross": gross, "cost": cost, "gross_low": gross, "gross_high": gross,
            "cost_low": cost, "cost_high": cost, "short_max": 0.005,
            "wall_ratio": 3.0, **changes}


@pytest.mark.parametrize("first,second,expected", [
    (projection(gross_low=0.01), projection(gross=0.045), "gain"),
    (projection(cost_high=0.09), projection(gross=0.045), "cost"),
    (projection(), projection(gross=0.045, gross_high=0.09), "rank"),
])
def test_routes_each_source_of_decision_uncertainty(first, second, expected):
    a, b, axis, _, buy = plan({A: first, B: second})
    assert (a, b, axis, buy) == (A, B, expected, True)


def test_cost_only_updates_wall_and_can_stop_without_kernel_reading():
    fs = {A: projection(), B: projection(gross=0.045)}
    assert choose("prior", fs, A, B, None, 1000, 100) == A
    assert choose("cost", fs, A, B, {"wall_s": 0.03}, 1000, 100) is None


def test_rank_has_access_to_alternative_but_gain_does_not():
    def effect(saving):
        return {"parent_median_us": 100, "probe_median_us": 100 - saving, "lower95": 1.2}

    fs = {A: projection(), B: projection(gross=0.045)}
    evidence = {"effects": {A: effect(25), B: effect(60)}}
    assert choose("gain", fs, A, B, evidence, 1000, 100) is None
    assert choose("rank", fs, A, B, evidence, 1000, 100) == B


def test_forecast_checks_receipt_pairing():
    with pytest.raises(ValueError, match="misaligned"):
        forecast([{"effect": {"size": 99}}], [{"effect": {"size": 100}}], 110, 1000)
