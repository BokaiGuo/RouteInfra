import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_cuda_probe_headroom import DESIGN, SPECS, pick_fixed, stratify  # noqa: E402
from run_cuda_second_probe import eligible  # noqa: E402


def test_parent_win_can_be_exhausted_relative_to_first_only():
    def compare(a, b):
        ratio = a / b
        return [{"lower95": ratio, "upper95": ratio}] * 2

    assert stratify(10, 8, [7, 9], compare)["stratum"] == "headroom"
    exhausted = stratify(10, 7, [8, 9], compare)
    assert exhausted["stratum"] == "exhausted"
    assert all(c["clears_parent"] and c["ruled_out"] for c in exhausted["candidates"])


def test_uncertainty_does_not_get_labeled_exhausted():
    def compare(a, b):
        return [{"lower95": 1.0, "upper95": 1.04}] * 2

    assert stratify(10, 8, [7], compare)["stratum"] == "inconclusive"


def test_fixed_baseline_uses_one_remaining_action_for_every_state():
    for cell, d in DESIGN.items():
        assert len({*d["calibration"], d["search"], *d["holdout"]}) == 5
        for first, _ in d["states"]:
            menu = eligible(SPECS[cell], first)
            action = pick_fixed(menu, d["ranking"])
            assert action == pick_fixed(list(reversed(menu)), d["ranking"])
            assert action in menu and action != first
