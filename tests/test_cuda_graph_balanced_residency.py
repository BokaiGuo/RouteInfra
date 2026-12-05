from collections import Counter
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_cuda_graph_balanced_residency as experiment


def test_fixed_marginals_and_counterbalanced_blocks():
    assert set(experiment.CALIBRATION).isdisjoint(experiment.HOLDOUT)
    for f, (a, b, *_) in enumerate(experiment.FAMILIES):
        for pattern, (values, expected) in experiment.workloads(f).items():
            assert Counter(values) == {a: experiment.COUNT, b: experiment.COUNT}
            lease = experiment.paced.Lease(a)
            paths = Counter(lease.step(i, shape) for i, shape in enumerate(values))
            assert paths[True, False] == expected
            assert paths[False, True] == 1
            blocks = [(kind, orientation) for p, kind, orientation in experiment.blocks(f)
                      if p == pattern]
            assert sorted(o for k, o in blocks if k == "effect") == ["ABBA", "BAAB"]
            assert sum(k == "sham" for k, _ in blocks) == 1


def make_cell(arm, service, capture=0, replay=False):
    return {"pattern": "short", "arm": arm, "capture_s": capture,
            "p99_submit_lag_s": 0, "p99_from_due_s": 0, "additional_allocated_bytes": 0,
            "rows": [(128, "replay" if replay else "eager", 0, 0, service, 0, 0),
                     (192, "eager", 0, 0, service, 0, 0)]}


@pytest.mark.parametrize("orientation", experiment.ORIENTATIONS)
def test_linear_drift_balanced_and_capture_charged_once_per_window(orientation):
    cells = [make_cell("eager" if label == "A" else "lease",
                       10 + i - (2 if label == "B" else 0),
                       1 if label == "B" else 0, label == "B")
             for i, label in enumerate(orientation)]
    result = experiment.block_result(("short", "effect", orientation), cells)
    assert (result["net_s"], result["replay_s"], result["eager_path_s"],
            result["capture_s"]) == (3, 2, 2, 1)


def control(value, good=True):
    return {"kind": "sham", "net_s": value, "gates_pass": good}


def test_calibration_and_local_sham_gate():
    data = {f: {"blocks": [control(-0.007), control(0.002)]}
            for f in experiment.CALIBRATION}
    assert experiment.calibrate(data) == 0.007
    assert experiment.calibrate({**data, experiment.CALIBRATION[0]: {}}) is None
    with pytest.raises(ValueError, match="disjoint"):
        experiment.calibrate({**data, experiment.HOLDOUT[0]: {}})
    effect = {"kind": "effect", "net_s": 0.010, "gates_pass": True}
    assert experiment.classify([effect, effect, control(0)], 0.007) == "lease"
    assert experiment.classify([effect, effect, control(.008)], 0.007) == "unresolved_noise"
    assert experiment.classify([effect, effect, control(0, False)], 0.007) == "invalid"
