import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_cuda_selective_short_probe import forecast, trigger  # noqa: E402


@pytest.mark.parametrize("lower,upper,cost,prior,expected", [
    (0.01, 0.10, 0.01, True, False),
    (-0.10, 0, 0.01, False, False),
    (-0.01, 0.10, 0.02, True, False),
    (-0.10, 0.01, 0.02, False, False),
    (-0.03, 0.10, 0.02, True, True),
    (-0.10, 0.03, 0.02, False, True),
    (-0.02, 0.02, 0.02, False, False),
])
def test_trigger_prices_the_correct_side_of_the_interval(lower, upper, cost, prior, expected):
    assert trigger(lower, upper, cost, prior) is expected


def test_forecast_uses_calibration_only_and_scales_costs():
    effect = {"size": 100, "lower95": 1.8, "upper95": 2.2,
              "parent_median_us": 20, "probe_median_us": 10}
    f = forecast([{"effect": effect, "wall_s": 0.1}], [{"effect": effect, "wall_s": 0.03}], 200, 20_000)
    assert f["full_cost_s"] == pytest.approx(0.4)
    assert f["short_ceiling_s"] == pytest.approx(0.12)
    assert f["point_s"] == pytest.approx(0.4)
    assert f["lower_s"] < f["point_s"] < f["upper_s"]


def test_forecast_rejects_misaligned_receipts():
    with pytest.raises(ValueError, match="sizes"):
        forecast([{"effect": {"size": 100}, "wall_s": 0.1}],
                 [{"effect": {"size": 200}, "wall_s": 0.03}], 110, 20_000)
