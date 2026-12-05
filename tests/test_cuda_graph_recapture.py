from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_cuda_graph_recapture as experiment


def test_equal_marginals_different_paid_capture_counts():
    for family, (a, b) in enumerate(experiment.FAMILIES):
        n = experiment.BURSTS * experiment.PER_BURST
        for kind, (values, replay) in experiment.workloads(family).items():
            assert Counter(values) == {a: n, b: n}
            state = experiment.paced.Recapture(a, experiment.BURSTS)
            paths = Counter(state.step(slot, shape) for slot, shape in enumerate(values))
            captures = experiment.BURSTS if kind == "short" else 1
            assert paths[(True, False, True)] == captures
            assert paths[(False, True, False)] == captures
            assert paths[(True, False, False)] == replay


def test_capture_budget_is_binding():
    state = experiment.paced.Recapture(128, 1)
    paths = [state.step(i, s) for i, s in enumerate((128, 128, 256, 256, 128, 128))]
    assert sum(p[2] for p in paths) == 1
    assert paths[-1] == (False, False, False)


def test_capture_cap_changes_realized_lifecycle_not_trace():
    short = experiment.workloads(0)["short"][0]
    assert experiment.expected_captures(short, 184, 1) == [1]
    assert experiment.expected_captures(short, 184, 3) == [1, 4081, 8161]
    assert experiment.expected_captures(short, 184, 5) == [1, 4081, 8161, 12241, 16321]


def test_inline_capture_is_not_double_charged():
    cell = {"rows": [(128, "eager", 0, 0, .001, .001, 0)],
            "p99_from_due_s": .001, "p99_submit_lag_s": 0, "additional_allocated_bytes": 0,
            "service_s": .001}
    alt = {**cell, "service_s": .006, "inline_captures": [(0, .005)]}
    assert experiment.contrast(cell, alt)["net_s"] == -.005


def test_failed_slo_does_not_prove_an_economic_reversal():
    blocks = [{"pattern": "short", "net_s": -.080, "gates_pass": good} for good in (True, False)]
    assert experiment.label(blocks, "short") == "invalid"
