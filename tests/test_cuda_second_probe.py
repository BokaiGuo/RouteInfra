from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_cuda_second_probe import (  # noqa: E402
    SPECS, eligible, evaluate_choice, mixed_menu, prompts,
)


def compare(a, b):
    speed = a[0] / b[0]
    return [{"speedup": speed, "lower95": speed, "upper95": speed}]


def test_feedback_is_withheld_without_changing_menu():
    base, receipt = {"first_probe": "X", "menu": {"A": "Y"}}, {"first_probe_us": 6.1}
    arms = prompts(base, receipt, {"feedback": 0, "withheld": 5})
    assert arms["feedback"]["first_probe_result"] == receipt
    assert arms["withheld"]["first_probe_result"] == {"status": "withheld"}
    assert all(arm["menu"] == base["menu"] for arm in arms.values())


def test_all_states_reserve_parent_and_first_and_use_disjoint_dimensions():
    for spec in SPECS.values():
        assert len(set((*spec["calibration"], spec["search"], *spec["holdout"]))) == 5
        for first in spec["first"]:
            assert first not in eligible(spec, first)
            assert spec["parent"] not in eligible(spec, first)
    spec = {"parent": (8,), "configs": ((8,), (5,), (7,), (9,))}
    assert mixed_menu(spec, (5,), compare)["passed"]
    assert not mixed_menu(spec, (9,), compare)["passed"]


def test_incremental_gain_is_relative_to_first_not_parent():
    parent, first, better, worse = (10,), (8,), (6,), (9,)
    assert evaluate_choice(parent, first, better, compare, compare)["incremental_win"]
    unchanged = evaluate_choice(parent, first, worse, compare, compare)
    assert unchanged["second_beats_parent"] and not unchanged["incremental_win"]
    invalid = evaluate_choice(parent, first, None, compare, compare)
    assert not invalid["valid"] and invalid["two_probe_deploy"] == first


def test_replacing_first_can_lose_on_holdout():
    def held(a, b):
        return compare(b, a)

    result = evaluate_choice((10,), (8,), (6,), compare, held)
    assert not result["incremental_win"] and result["incremental_loss"]
