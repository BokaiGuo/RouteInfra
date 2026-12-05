import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_cuda_first_profit import CAL, QUEUES, audit, stage_ev  # noqa: E402


def test_disjoint_scope():
    sizes = sum(QUEUES, ()) + CAL
    assert len(set(sizes)) == len(sizes)


def test_stage_rank_pays_for_rejections_and_has_no_credit_when_full_cannot_fit():
    p = dict(gain_us=2, short_reserve_s=.01, full_reserve_s=.03, scenarios=[
        dict(short_s=.02, full_s=.03, warm_reserve_s=.03, short_floor_s=.2, full_floor_s=.2),
        dict(short_s=.01, full_s=.03, warm_reserve_s=.03, short_floor_s=.0, full_floor_s=.2),
    ])
    assert stage_ev(p, .045) == pytest.approx(-.015)
    assert stage_ev(p, .08) == pytest.approx((.32 - .05 - .01) / 2)


def test_first_profitable_switch_includes_prior_failures_in_debit():
    rows = [
        dict(size=1, bought=True, switched=False, short_s=.01, full_s=0, cumulative_s=.01, overrun_s=0),
        dict(size=2, bought=True, switched=True, short_s=.01, full_s=.02, cumulative_s=.04, overrun_s=0),
        dict(size=3, bought=True, switched=True, short_s=.01, full_s=.03, cumulative_s=.08, overrun_s=0),
    ]
    result = audit(rows, {2: .02, 3: .07})
    assert result["first_paying_debit_s"] == .08
    assert result["net_s"] == pytest.approx(.01)
