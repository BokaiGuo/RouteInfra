import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_cuda_confirmation_cost import predict  # noqa: E402


def test_setup_is_paid_once_and_warm_pairs_are_extrapolated():
    actual = predict([0.012, 0.002, 0.004], 0.05, 3)
    assert actual == pytest.approx({
        "prior_only": 0.050, "historical_ratio": 0.054, "setup_marginal": 0.045,
    })


def test_full_campaign_requires_no_extrapolation():
    assert predict([0.009, 0.002, 0.003], 0.05, 3, full=3)["setup_marginal"] == pytest.approx(0.014)


@pytest.mark.parametrize("pairs,prior,ratio", [
    ([0.01], 0.1, 2), ([0.01, 0.0], 0.1, 2),
    ([0.01, float("nan")], 0.1, 2), ([0.01, 0.02], 0.1, -1),
    ([0.01, 0.02], float("inf"), 2),
])
def test_invalid_cost_receipts_are_rejected(pairs, prior, ratio):
    with pytest.raises(ValueError):
        predict(pairs, prior, ratio)
