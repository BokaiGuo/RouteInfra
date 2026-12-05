import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_cuda_stop_probe import classify, parse_action, score  # noqa: E402


def test_stop_saves_or_misses_only_against_a_realizable_opportunity():
    stop = parse_action("STOP", {"A": (3, 32)})
    assert score(stop, {(3, 32): {"win": False}})["saved_without_missed_win"]
    missed = score(stop, {(3, 32): {"win": True}})
    assert missed["missed_win_by_stop"] and not missed["probes"]
    invalid = score(parse_action(None, {}), {(3, 32): {"win": True}})
    assert not invalid["valid"] and not invalid["explicit_stops"]
    assert invalid["opportunity_not_realized"]


def test_probe_cost_and_win_are_separate():
    action = parse_action("A", {"A": (3, 32)})
    assert score(action, {(3, 32): {"win": True}})["wins"]
    loss = score(action, {(3, 32): {"win": False, "loss": True}})
    assert loss["probes"] and not loss["wins"] and loss["losses"]


def test_headroom_is_relative_to_promoted_incumbent():
    def compare(a, b):
        return [{"lower95": a / b, "upper95": a / b}] * 2

    assert classify(8, [6, 9], compare) == "headroom"
    assert classify(6, [8, 9], compare) == "exhausted"
    assert classify(6, [], compare) == "inconclusive"
