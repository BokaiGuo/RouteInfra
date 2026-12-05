import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_cuda_attention_mode_ranking import (  # noqa: E402
    C, F, CAL, QUEUES, SCOPES, configs, design, factorial_audit,
)


def test_calibration_and_evaluation_shapes_are_disjoint_and_fresh():
    assert set(CAL).isdisjoint(n for queue in QUEUES for n in queue)
    assert len(CAL) == len(set(CAL))
    assert len({n for queue in QUEUES for n in queue}) == sum(map(len, QUEUES))


def test_operator_variant_and_invocation_policy_are_orthogonal():
    assert configs("eager") == ((F,), (C,))
    assert configs("graph_capture") == ((F,), (C,))
    assert configs("graph_resident") == configs("graph_capture")
    assert set(SCOPES) == {"eager", "graph_capture", "graph_resident"}


def test_common_cap_requires_two_admissible_choices_per_queue_and_scope():
    plans = {
        scope: {
            n: {"short_reserve_s": .01, "full_reserve_s": .01, "gain_us": 1.0}
            for queue in QUEUES for n in queue
        }
        for scope in SCOPES
    }
    caps, counts = design(plans)
    assert caps == {scope: .025 for scope in SCOPES}
    assert all(all(count >= 2 for count in counts[cap][scope])
               for scope, cap in caps.items())


def test_acquisition_costs_get_separate_frozen_budgets():
    reserves = {"eager": .02, "graph_capture": .08, "graph_resident": .03}
    plans = {
        scope: {
            n: {"short_reserve_s": reserves[scope] / 2,
                "full_reserve_s": reserves[scope] / 2, "gain_us": 1_000}
            for queue in QUEUES for n in queue
        }
        for scope in SCOPES
    }
    caps, _ = design(plans)
    assert caps == {"eager": .025, "graph_capture": .1, "graph_resident": .035}


def test_factorial_audit_measures_mode_backend_interaction_on_same_shape_seed():
    def receipt(cudnn, flash):
        return {"samples": [
            {"pair": i, "config": [C], "us": cudnn, "correct": True}
            for i in range(3)
        ] + [
            {"pair": i, "config": [F], "us": flash, "correct": True}
            for i in range(3)
        ]}
    rows = []
    for size in (queue[0] for queue in QUEUES):
        for seed in (1, 2):
            rows.extend((
                {"size": size, "seed": seed, "mode": "eager",
                 "held": receipt(12, 10)},
                {"size": size, "seed": seed, "mode": "graph",
                 "held": receipt(8, 10)},
            ))
    result = factorial_audit({"rows": rows})
    assert result["shapes"] == len(QUEUES)
    assert result["mean_eager_cudnn_minus_flash_us"] == 2
    assert result["mean_graph_cudnn_minus_flash_us"] == -2
    assert result["mean_difference_in_differences_us"] == 4
