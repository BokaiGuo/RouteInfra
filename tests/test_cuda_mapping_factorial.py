from __future__ import annotations

import pytest

from scripts.run_cuda_mapping_factorial import (
    CONFIGS,
    _bootstrap_median_ci,
    _config_label,
)


def test_factorial_covers_each_declared_items_and_block_size_pair() -> None:
    assert len(CONFIGS) == 12
    assert len(set(CONFIGS)) == 12
    assert {items for items, _ in CONFIGS} == {1, 2, 4, 8}
    assert {threads for _, threads in CONFIGS} == {64, 128, 256}


def test_config_label_is_stable_and_unambiguous() -> None:
    assert _config_label((4, 128)) == "items4_threads128"


def test_bootstrap_median_ci_is_deterministic() -> None:
    values = [1.0, 1.1, 1.2, 1.3, 1.4]

    assert _bootstrap_median_ci(values, seed=9, samples=1000) == (
        _bootstrap_median_ci(values, seed=9, samples=1000)
    )


@pytest.mark.parametrize("values", [[], [0.0], [-1.0], [float("inf")]])
def test_bootstrap_median_ci_rejects_invalid_values(values: list[float]) -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        _bootstrap_median_ci(values, seed=1, samples=100)
