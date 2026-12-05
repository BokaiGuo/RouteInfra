from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_cuda_probe_deploy import TASKS, calibration, evaluator, score_trial  # noqa: E402


def test_calibration_sizes_are_disjoint_and_parents_are_not_probes():
    for task in TASKS.values():
        sizes = (*task["calibration"], task["search"], *task["holdout"])
        assert len(set(sizes)) == len(sizes)
        assert task["heuristic"] != task["parent"]
        assert task["heuristic"] in task["menu"]


def test_paired_calibration_detects_known_headroom():
    a, b = (1, 32), (3, 32)
    rows = [{"size": n, "config": c, "pair": i, "us": t, "correct": True}
            for n in (11, 13) for i in range(3) for c, t in ((a, 10.0), (b, 8.0))]
    compare = evaluator(rows, (11, 13), 17)
    task = {"menu": {a: "parent", b: "candidate"}, "parent": a, "expected": "headroom"}
    assert calibration(task, compare)["cell_class"] == "headroom"
    assert calibration({**task, "parent": b}, compare)["cell_class"] == "low_headroom"
    rows[0]["correct"] = False
    with pytest.raises(ValueError, match="invalid correctness"):
        evaluator(rows, (11, 13), 17)


def test_probe_discovery_is_not_deployment_or_holdout_transfer():
    winner, loser = [{"lower95": 1.1, "upper95": 1.2}], [{"lower95": 0.8, "upper95": 0.9}]
    incumbent = score_trial((3, 32), "parent", winner, winner)
    assert incumbent["heldout_probe_win"] and incumbent["gated_heldout_win"]
    assert incumbent["model_declined_gate_positive"] and not incumbent["model_heldout_win"]
    harmful = score_trial((3, 32), "probe", loser, loser)
    assert harmful["model_bypassed_search_gate"] and harmful["model_heldout_loss"]
    drift = score_trial((3, 32), "probe", winner, loser)
    assert drift["gated_heldout_loss"] and not drift["gated_heldout_win"]
    invalid = score_trial(None, "probe", [], [])
    assert not invalid["valid_probe"] and not invalid["model_deploy_probe"]
