import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_cuda_wall_budget_transfer import (  # noqa: E402
    CAL, CHALLENGER, INCUMBENT, TEST, replay,
)


def plan(n=1, gain=2):
    return {"size": n, "gain_us": gain, "short_reserve_s": .1, "full_reserve_s": .2}


def receipt(count, wall):
    return {"wall_s": wall, "warm_pair_s": .005,
            "samples": [{"pair": i, "config": c, "us": t, "correct": True}
                        for i in range(count) for c, t in ((INCUMBENT, 10), (CHALLENGER, 8))]}


def test_reuse_gate_and_reservation_never_read_unbought_receipts():
    assert set(CAL).isdisjoint(TEST)
    assert replay([plan()], {}, "fixed", 1000)[0]["reason"] == "preprobe_reuse"
    assert replay([plan()], {}, "fixed", 1_000_000, .29)[0]["reason"] == "short_reservation"


def test_observed_short_cost_can_block_confirmation():
    row = replay([plan()], {1: {"short": receipt(2, .25)}}, "fixed", 1_000_000, .4)[0]
    assert row["reason"] == "full_reservation" and row["cumulative_s"] == .25


def test_overrun_cannot_switch_or_spend_again():
    evidence = {1: {"short": receipt(2, .1), "full": receipt(12, .6)}}
    first, second = replay([plan(), plan(2)], evidence, "fixed", 1_000_000)
    assert first["overrun_s"] > 0 and not first["switched"]
    assert not second["bought"] and second["cumulative_s"] == first["cumulative_s"]


def test_priority_policy_can_stop_without_buying_remaining_probes():
    plans = [plan(1, gain=0), plan(2, gain=0)]
    rows = replay(plans, {}, "ranked", 1_000_000, priority=lambda _p, _b: -0.01,
                  stop_if_nonpositive=True)
    assert [r["reason"] for r in rows] == ["policy_stop", "policy_stop"]
    assert not any(r["bought"] for r in rows)
