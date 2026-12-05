import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_cuda_graph_cpu_layout as experiment


def test_sham_gate_requires_all_contexts_and_honors_fixed_limit():
    rows = {f: {"blocks": [{"pattern": p, "layout": "split", "gates_pass": True,
                            "net_s": -.005} for p in experiment.balanced.PATTERNS]}
            for f in experiment.SHAM_FAMILIES}
    assert experiment.validate_layout(rows, "split")["passes"]
    rows[0]["blocks"][0]["net_s"] = -.00501
    assert not experiment.validate_layout(rows, "split")["passes"]
    rows[0]["blocks"].pop()
    assert not experiment.validate_layout(rows, "split")["passes"]


def test_cpu_layout_does_not_choose_smt_siblings(tmp_path):
    for cpu, siblings in enumerate(("0-1", "0-1", "2-3", "2-3")):
        topology = tmp_path / f"cpu{cpu}" / "topology"
        topology.mkdir(parents=True)
        (topology / "thread_siblings_list").write_text(siblings)
        (topology / "physical_package_id").write_text("0")
    assert experiment.cpu_layout({0, 1, 2, 3}, tmp_path) == (0, 2)


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="Linux affinity required")
def test_paced_affinity_restores_caller():
    initial = os.sched_getaffinity(0)
    if len(initial) < 2:
        pytest.skip("two allowed CPUs required")
    consumer, producer = sorted(initial)[:2]
    observed = []

    def execute(slot, shape):
        observed.append(os.sched_getaffinity(0))
        return "eager", 0

    rows = experiment.paced.paced((128,), execute, affinity=(consumer, producer))
    assert len(rows) == 1
    assert observed == [{consumer}]
    assert os.sched_getaffinity(0) == initial
