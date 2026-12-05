from collections import Counter
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_cuda_graph_reuse_payback as experiment


def test_shape_families_are_disjoint_and_only_order_changes():
    assert set(experiment.CALIBRATION).isdisjoint(experiment.HOLDOUT)
    shapes = [shape for family in experiment.FAMILIES for shape in family[:2]]
    assert len(set(shapes)) == len(shapes)
    for family, (a, b, count, *_) in enumerate(experiment.FAMILIES):
        for values, expected in experiment.workloads(family).values():
            assert Counter(values) == {a: count, b: count}
            lease = experiment.paced.Lease(a)
            observed = Counter(lease.step(i, s) for i, s in enumerate(values))
            assert observed[True, False] == expected
            assert observed[False, True] == 1


def test_cost_is_frozen_on_calibration_and_locality_changes_action():
    def cases():
        return {p: [{"seed": seed, "gates_pass": True, "capture_s": 0.025,
                     "saving_per_replay_s": 0.00001} for seed in experiment.SEEDS]
                for p in experiment.PATTERNS}

    training = {f: cases() for f in experiment.CALIBRATION}
    rule = experiment.fit(training)
    assert experiment.decisions(rule, 5700, 2800) == {
        "always_eager": "eager", "histogram": "lease", "locality": "eager"}
    assert experiment.decisions(rule, 5700, 3500)["locality"] == "lease"
    with pytest.raises(ValueError, match="exactly"):
        experiment.fit({**training, experiment.HOLDOUT[0]: cases()})


def test_failed_cells_are_reported_not_given_zero_oracle_payoff():
    row = experiment.score(2200, [{"decision": "lease", "net_service_wall_s": 0.02},
                                  {"decision": "invalid"}], {"locality": "eager"})
    assert row["label"] == "invalid"
    assert row["policy_net_s"]["locality"] is None


def test_inadequate_calibration_fails_closed():
    rule = experiment.fit({f: {"short": [{"gates_pass": False}]}
                           for f in experiment.CALIBRATION})
    assert rule["status"] == "insufficient_calibration"
    assert set(experiment.decisions(rule, 5700, 5700).values()) == {"eager"}
