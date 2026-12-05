from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_cuda_graph_input_ownership as experiment


def grid():
    return [
        {"length": length, "seed": seed, "capture_s": 2.5, "correct": True,
         "direct_extra_bytes": 0, "staged_extra_bytes": experiment.MEMORY_LIMIT + 1,
         "pairs": [{"eager": 3.0, "direct": 2.0, "staged": 4.0}]}
        for length in experiment.SHAPES for seed in experiment.SEEDS
    ]


def test_cost_accounting_and_memory_gate():
    result = experiment.summarize(grid())[experiment.SHAPES[0]]
    assert result["direct"]["median_projected_net_s"][100] == 97.5
    assert result["direct"]["break_even_requests_by_seed"] == [3, 3, 3]
    assert result["direct"]["correct_and_memory_gate"]
    assert result["staged"]["break_even_requests_by_seed"] == [None, None, None]
    assert not result["staged"]["correct_and_memory_gate"]


def test_incomplete_grid_fails_closed():
    with pytest.raises(ValueError, match="incomplete or duplicate"):
        experiment.summarize(grid()[:-1])
