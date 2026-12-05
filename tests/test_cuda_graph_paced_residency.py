from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_cuda_graph_paced_residency as experiment


def test_paired_traces_preserve_shape_count_and_change_reuse_distance():
    for family in range(len(experiment.FAMILIES)):
        clustered = experiment.sequence(family, "clustered")
        spread = experiment.sequence(family, "spread")
        assert len(clustered) == len(spread)
        assert experiment.Counter(clustered) == experiment.Counter(spread)
        assert clustered != spread


def test_one_slot_lease_expires_on_scheduled_idle_gap():
    state = experiment.Lease(128)
    assert state.step(0, 128) == (True, False)
    assert state.step(1, 512) == (False, False)
    assert state.step(2, 128) == (False, True)


def test_summary_requires_stable_positive_and_negative_decisions():
    results = []
    for family in range(len(experiment.FAMILIES)):
        for seed in experiment.SEEDS:
            clustered = {"seed": seed, "net_service_wall_s": 0.1,
                         "gates_pass": True, "decision": "lease"}
            spread = {"seed": seed, "net_service_wall_s": -0.1,
                      "gates_pass": True, "decision": "eager"}
            results.append({
                "family": family,
                "seed": seed,
                "cells": [
                    {"pattern": "clustered", "arm": "eager", "service_s": 1,
                     "capture_s": 0, "p99_submit_lag_s": 0,
                     "p99_from_due_s": 0, "additional_allocated_bytes": 0},
                    {"pattern": "clustered", "arm": "lease", "service_s": 0.8,
                     "capture_s": 0.1, "p99_submit_lag_s": 0,
                     "p99_from_due_s": 0, "additional_allocated_bytes": 0},
                    {"pattern": "spread", "arm": "eager", "service_s": 1,
                     "capture_s": 0, "p99_submit_lag_s": 0,
                     "p99_from_due_s": 0, "additional_allocated_bytes": 0},
                    {"pattern": "spread", "arm": "lease", "service_s": 1.2,
                     "capture_s": 0.1, "p99_submit_lag_s": 0,
                     "p99_from_due_s": 0, "additional_allocated_bytes": 0},
                ],
                "_expected": (clustered, spread),
            })
    for result in results:
        # Verify the comparator uses service delta minus one-time capture cost.
        for pattern, expected in zip(experiment.PATTERNS, result["_expected"], strict=True):
            cells = {c["arm"]: c for c in result["cells"] if c["pattern"] == pattern}
            assert experiment.compare(cells["eager"], cells["lease"])["decision"] == expected["decision"]
        result.pop("_expected")
    assert experiment.summarize(results)["advance"]


def test_failed_queue_gate_cannot_be_offset_by_latency_savings():
    result = experiment.compare(
        {"service_s": 1, "p99_submit_lag_s": 0, "p99_from_due_s": 0,
         "additional_allocated_bytes": 0},
        {"service_s": 0.5, "capture_s": 0.1, "p99_submit_lag_s": 0.003,
         "p99_from_due_s": 0.005, "additional_allocated_bytes": 0},
    )
    assert result["net_service_wall_s"] > 0
    assert not result["gates_pass"]
    assert result["decision"] == "invalid"
