from collections import Counter
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_cuda_attention_block_probe_gate as exp


@pytest.mark.parametrize("family", range(len(exp.FAMILIES)))
def test_siblings_change_locality_not_shape_frequencies_or_arrival_count(family):
    a = exp.trace(family, "clustered")
    b = exp.trace(family, "spread")
    assert a != b and Counter(a) == Counter(b)


def test_capture_scope_and_eviction():
    assert exp.route("on_demand", False, -1, 0, 48, 48, 1) == ("eager", False)
    assert exp.route("on_demand", False, -1, 1, 48, 48, 2) == ("capture", False)
    assert exp.route("on_demand", True, 1, 2, 48, 48, 3) == ("replay", False)
    assert exp.route("on_demand", True, 1, 4, 80, 48, 0) == ("eager", True)
    assert exp.route("fixed", True, 1, 10, 48, 48, 1) == ("replay", False)
    assert exp.route("fixed", True, 1, 10, 80, 48, 10) == ("eager", False)


def test_cost_comparison_keeps_both_latency_and_memory_gates():
    parent = dict(correct_preflight=True, p99_s=.001,
                  capture_memory_delta_bytes=0, cost_s=.2)
    child = {**parent, "cost_s": .1}
    assert exp.contrast(parent, child)["eligible"]
    assert exp.contrast(parent, child)["saving_s"] == pytest.approx(.1)
    assert not exp.contrast({**parent, "p99_s": .1}, child)["eligible"]
    assert not exp.contrast(
        parent, {**child, "capture_memory_delta_bytes": exp.EXTRA_BYTES + 1}
    )[
        "eligible"
    ]
    assert not exp.contrast(parent, {"correct_preflight": False})["eligible"]


def test_lifecycle_reuses_trace_and_only_one_capture_is_charged():
    assert exp.TRACES_PER_LIFECYCLE > 1
    parent = dict(correct_preflight=True, p99_s=.001,
                  capture_memory_delta_bytes=0, cost_s=.8)
    graph = {**parent, "cost_s": .7, "fixed_setup_s": .02}
    assert exp.contrast(parent, graph)["saving_s"] == pytest.approx(.1)


def test_inline_capture_stall_is_part_of_request_latency():
    assert exp.service_latency_s(.001, .025) == pytest.approx(.026)
    parent = dict(correct_preflight=True, p99_s=.001,
                  capture_request_max_latency_s=0,
                  capture_memory_delta_bytes=0, cost_s=.2)
    inline_capture = {
        **parent, "p99_s": .001,
        "capture_request_max_latency_s": exp.service_latency_s(.001, .025),
        "cost_s": .3,
    }
    assert not exp.contrast(parent, inline_capture)["eligible"]


def test_reuse_frontier_charges_capture_once_and_uses_paired_prefixes():
    parent = dict(
        correct_preflight=True, p99_s=.001, capture_memory_delta_bytes=0,
        cost_s=.4, trace_busy_s=[.1, .1, .1, .1],
    )
    graph = {
        **parent, "cost_s": .42, "fixed_setup_s": .05,
        "trace_busy_s": [.08, .08, .08, .08],
    }
    frontier = exp.contrast(parent, graph)["reuse_frontier"]
    assert [point["net_saving_s"] for point in frontier] == pytest.approx(
        [-.03, -.01, .01, .03]
    )
