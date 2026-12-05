from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_vllm_paced_graph_feedback as experiment


def probe(mean_s, p99_s=0.1, captured=True):
    return {
        "mean_s": mean_s,
        "p99_s": p99_s,
        "all_requests_ok": True,
        "graph_captured": captured,
    }


def test_graph_mode_only_changes_at_same_compile_level():
    eager = experiment.server_command("eager", 9001)
    graph = experiment.server_command("graph", 9002)
    eager_config = eager[eager.index("--compilation-config") + 1]
    graph_config = graph[graph.index("--compilation-config") + 1]
    assert '"level": 3' in eager_config
    assert '"level": 3' in graph_config
    assert '"cudagraph_mode": "NONE"' in eager_config
    assert '"cudagraph_mode": "FULL_AND_PIECEWISE"' in graph_config


def test_frozen_deterministic_gate_uses_probe_only_and_fails_closed():
    eager = probe(0.010)
    graph = probe(0.009)
    choice = experiment.deterministic_choice(
        eager, graph, 10.0, p99_slo_s=0.2, horizon_requests=100_000
    )
    assert choice["choice"] == "graph"
    assert experiment.deterministic_choice(
        eager, probe(0.009, p99_s=0.3), 10.0,
        p99_slo_s=0.2, horizon_requests=100_000,
    )["choice"] == "eager"
    assert experiment.deterministic_choice(
        eager, probe(0.009, captured=False), 10.0,
        p99_slo_s=0.2, horizon_requests=100_000,
    )["choice"] == "eager"


def test_shape_families_have_calibration_pilot_and_unseen_holdouts():
    assert experiment.FAMILY_TOKENS[0] != experiment.FAMILY_TOKENS[1]
    assert set(experiment.make_tasks((1,))[0]).issuperset(
        {"family", "task_id", "rate_rps", "pattern"}
    )
    assert len(experiment.make_tasks((2, 3))) == 12
    assert experiment.make_tasks((1,))[0]["task_id"].startswith("f1-")


def test_clustered_and_spread_preserve_shape_counts():
    from collections import Counter

    for family in range(len(experiment.FAMILY_TOKENS)):
        clustered = experiment.request_lengths(family, "clustered", 6)
        spread = experiment.request_lengths(family, "spread", 6)
        assert Counter(clustered) == Counter(spread)
        assert clustered != spread
