import pytest

from routeinfra.research.performance_evolution.ablation_audit import audit
from routeinfra.research.performance_evolution.counter_feedback import counter_feedback


def test_counter_feedback_reports_missing_without_inferring_causes():
    csv = '==PROF== Connected\n"Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
    baseline = csv + '"kernel","dram","%","50"\n"kernel","dram","%","60"\n'
    candidate = csv + '"kernel","dram","%","45"\n"kernel","sm","%","n/a"\n'
    report = counter_feedback(baseline, candidate, ("dram", "sm"))
    assert report["causal"] is False
    assert report["metrics"][0]["delta"] == -10
    assert report["metrics"][0]["baseline_range"] == [50, 60]
    assert report["missing"] == {"baseline": ["sm"], "candidate": ["sm"]}
    assert counter_feedback(csv, candidate)["status"] == "no_matched_counters"


def test_ablation_audit_pairs_budget_and_counts_unique_verified_candidates():
    miss = {"correct": False, "speedup": None, "wall_s": 2}
    hit = {"correct": True, "speedup": 1.6, "wall_s": 3, "candidate_digest": "same"}
    common = dict(task="gemm", seed=1, protocol_digest="p", budget=2)
    binary = {**common, "arm": "binary", "proposals": [miss, miss]}
    cex = {**common, "arm": "counterexample", "proposals": [hit, hit]}
    result = audit((binary, cex), "H1", min_seeds=1)["pairs"][0]["arms"]
    assert result["binary"] == {"hit": False, "verified_fast": 0, "first_hit": None, "wall_s": 4}
    assert result["counterexample"]["verified_fast"] == 1
    assert result["counterexample"]["first_hit"] == 1
    with pytest.raises(ValueError, match="seeds"):
        audit((binary, cex), "H1")
    with pytest.raises(ValueError, match="missing matched"):
        audit((binary,), "H1")
