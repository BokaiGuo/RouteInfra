import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_cuda_precall_screen import audit_outcome, screen  # noqa: E402


MENU = ((1, 32), (3, 32))
LOSER, WINNER = MENU


def row(lower, upper, *, cost=0.1):
    return {"wall_s": cost, "effect": {
        "lower95": lower, "upper95": upper, "parent_median_us": 10, "probe_median_us": 5,
    }}


def test_unknown_receipt_cannot_justify_stop():
    only_loser = {LOSER: [row(0.5, 0.6)]}
    assert screen(MENU, only_loser, 1, "receipt_first")["action"] == "call"
    assert screen(MENU, {}, 1, "screen_stop")["action"] == "call"


def test_complete_negative_evidence_stops_before_call():
    evidence = {LOSER: [row(0.5, 0.6)], WINNER: [row(1.9, 2.1)]}
    assert screen(MENU, evidence, 100, "screen_stop")["action"] == "stop"
    assert screen(MENU, evidence, 100, "always_call")["action"] == "call"


def test_direct_routing_requires_clear_economic_and_technical_gain():
    evidence = {LOSER: [row(0.5, 0.6)], WINNER: [row(1.9, 2.1)]}
    assert screen(MENU, evidence, 20_000, "receipt_first")["action"] == "call"
    assert screen(MENU, evidence, 100_000, "receipt_first") == {
        "action": "receipt_probe", "candidate": WINNER,
    }
    assert screen(MENU, evidence, 100_000, "screen_stop")["action"] == "call"


def test_holdout_rejected_proposal_still_costs_probe_wall():
    assert audit_outcome(row(1.01, 2.0), 100_000) == -0.1
    assert audit_outcome(row(1.5, 2.0), 100_000) == 0.4
