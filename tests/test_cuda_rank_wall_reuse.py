import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_cuda_rank_wall_reuse import pick, wall_costs  # noqa: E402


def test_shared_setup_charged_once_for_either_confirmation():
    rows = [{"config": c, "host_s": t} for c, t in [
        ("b", 0.012), ("p", 0.002), ("a", 0.001),
        ("p", 0.002), ("b", 0.003), ("a", 0.001),
    ]]
    assert wall_costs(rows, "p", ("a", "b"), full_pairs=12) == pytest.approx(
        {"a": 0.045, "b": 0.069})
    rows[0]["host_s"] = 0.002
    assert wall_costs(rows, "p", ("a", "b"), full_pairs=12) == pytest.approx(
        {"a": 0.036, "b": 0.060})


def test_invalid_wall_receipts_fail_closed():
    with pytest.raises(ValueError, match="invalid host"):
        wall_costs([{"config": "p", "host_s": float("nan")}], "p", ("a", "b"))
    with pytest.raises(ValueError, match="missing warm"):
        wall_costs([{"config": "p", "host_s": 0.001}], "p", ("a", "b"))


def test_cost_update_alone_can_switch_candidate_or_stop():
    gross = {"a": 0.020, "b": 0.018}
    assert pick(gross, {"a": 0.010, "b": 0.010}) == "a"
    assert pick(gross, {"a": 0.013, "b": 0.008}) == "b"
    assert pick(gross, {"a": 0.020, "b": 0.018}) is None
