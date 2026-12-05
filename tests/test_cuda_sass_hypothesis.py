from __future__ import annotations

import pytest

from scripts.run_cuda_sass_hypothesis import (
    _bootstrap_median_ci,
    _parse_ncu_csv,
)


def test_bootstrap_median_ci_is_deterministic_and_contains_constant_ratio() -> None:
    ratios = [0.5] * 12

    first = _bootstrap_median_ci(ratios, seed=17, samples=1000)
    second = _bootstrap_median_ci(ratios, seed=17, samples=1000)

    assert first == second == (0.5, 0.5)


@pytest.mark.parametrize("ratios", [[], [0.0], [-1.0], [float("nan")]])
def test_bootstrap_median_ci_rejects_invalid_ratios(ratios: list[float]) -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        _bootstrap_median_ci(ratios, seed=1, samples=100)


def test_ncu_csv_parser_extracts_metric_provenance() -> None:
    text = (
        "NCU output preamble\n"
        '"ID","Section Name","Metric Name","Metric Unit","Metric Value"\n'
        '"0","Occupancy","Achieved Occupancy","%","79.89"\n'
    )

    assert _parse_ncu_csv(text) == {
        "Achieved Occupancy": {
            "section": "Occupancy",
            "unit": "%",
            "value": "79.89",
        }
    }


def test_ncu_csv_parser_fails_closed_without_recognized_header() -> None:
    assert _parse_ncu_csv('"Metric","Value"\n"Duration","17"\n') == {}
