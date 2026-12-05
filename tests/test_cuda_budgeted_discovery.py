import sys
from pathlib import Path
from math import isclose

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_cuda_budgeted_discovery import (  # noqa: E402
    FULL, LEAD, RIVAL, SIZES, SLOTS, allocation, score, should_confirm, should_switch,
)


def receipt(n, saving, wall):
    return {"wall_s": wall, "warm_pair_s": .001,
            "samples": [{"pair": i, "config": c, "us": t, "correct": True}
                        for i in range(n) for c, t in ((LEAD, 10), (RIVAL, 10 - saving))]}


def test_precommitted_allocations_match_short_budget():
    arms = allocation(SIZES)
    assert len(arms["fixed"]) == len(arms["receipt_local"]) == SLOTS
    assert arms["fixed"] != arms["receipt_local"]
    assert arms["abstain"] == []


def test_short_cannot_authorize_unprofitable_full_confirmation():
    short = receipt(2, 1.0, .02)
    assert not should_confirm(short, 20_000)
    assert should_confirm(short, 100_000)
    assert not should_switch(short, receipt(FULL, 1.0, .09), 100_000)


def test_failed_confirmation_and_wrong_switch_remain_costs():
    short = receipt(2, 1.0, .02)
    full = receipt(FULL, 1.0, .04)
    held = receipt(FULL, -.5, .06)
    stopped = score(True, True, False, short, full, held, 100_000)
    wrong = score(True, True, True, short, full, held, 100_000)
    assert isclose(stopped["net_s"], -.06)
    assert isclose(wrong["net_s"], -.11)
    assert wrong["slower_switch"] and wrong["unpaid_switch"]
