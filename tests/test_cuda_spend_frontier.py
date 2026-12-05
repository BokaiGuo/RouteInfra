import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_cuda_spend_frontier as frontier  # noqa: E402


def test_queue_split():
    sizes = sum(frontier.QUEUES, ())
    assert len(sizes) == len(set(sizes))
    assert set(sizes).isdisjoint(set(frontier.CAL) | set(frontier.TEST))


def test_spend_checkpoint_charges_short_but_not_future_reward_or_later_work():
    trace = [
        dict(size=1, bought=True, confirmed=True, switched=True, short_s=.1, full_s=.3),
        dict(size=2, bought=True, confirmed=False, switched=False, short_s=.01, full_s=0),
    ]
    middle = frontier.snapshot(trace, {}, .2)
    assert middle["net_s"] == -.1
    assert middle["unused_s"] == .1
    assert middle["pending"] == {"size": 1, "stage": "full"}
    at_end = frontier.snapshot(trace, {1: .7}, .4)
    assert at_end["switches"] == 1
    assert at_end["net_s"] == pytest.approx(.3)
    assert at_end["shorts"] == 1


def test_failed_full_is_charged_if_and_only_if_completed_at_cutoff():
    trace = [dict(size=1, bought=True, confirmed=True, switched=False, short_s=.1, full_s=.3)]
    assert frontier.snapshot(trace, {}, .4)["net_s"] == -.4
    assert frontier.snapshot(trace, {}, .3)["net_s"] == -.1


def test_horizon_uses_only_leave_one_out_feasible_calibration(monkeypatch):
    def fake_forecast(other, n):
        assert n not in other
        return dict(size=n, gain_us={1: 1.4, 2: 1.0, 3: 1000}[n],
                    short_reserve_s=.05, full_reserve_s=.15 if n != 3 else 1)

    monkeypatch.setattr(frontier, "forecast", fake_forecast)
    reuse, audit = frontier.calibrate({1: [], 2: [], 3: []})
    assert reuse == 160_000
    assert audit["eligible"] == 2 and audit["passed"][reuse] == 1
