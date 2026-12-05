import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_cuda_rank_value_transfer import bucket, fit, worth_buying  # noqa: E402


def test_signed_value_includes_harm_and_no_change():
    model = fit([
        {"shape": i, "ratio": 2, "changed": changed, "gross_over_fee": gain, "actual_over_fee": 1}
        for i, (changed, gain) in enumerate([(True, 4), (True, -2), (False, 0)])
    ])
    cell = model["medium"]
    assert cell["change_probability"] == pytest.approx(2/3)
    assert cell["signed_gain_if_changed"] == 1
    assert cell["expected_gain"] == pytest.approx(2/3)
    assert not worth_buying(model, 2, 1)


def test_positive_value_requires_multiple_shapes_and_support():
    row = {"shape": 19, "ratio": 6, "changed": True, "gross_over_fee": 2, "actual_over_fee": 1}
    assert not worth_buying(fit([row, row]), 6, 1)
    model = fit([row, {**row, "shape": 31}])
    assert worth_buying(model, 6, 1)
    assert not worth_buying(model, 1, 1)
    assert (bucket(1), bucket(3), bucket(3.01)) == ("low", "medium", "high")
