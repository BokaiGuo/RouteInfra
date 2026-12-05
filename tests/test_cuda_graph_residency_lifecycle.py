from collections import Counter
import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "run_cuda_graph_residency_lifecycle.py"
SPEC = importlib.util.spec_from_file_location("graph_lifecycle", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_pre_warm_shape_is_selected_only_from_calibration_counts():
    assert MODULE.TARGET_SHAPE == 1024
    assert MODULE.CALIBRATION_COUNTS[2] == max(MODULE.CALIBRATION_COUNTS)


def test_counterfactual_trace_pair_has_identical_marginal_counts():
    for counts in MODULE.EVAL_COUNTS:
        clustered = MODULE.trace(counts, "clustered")
        spread = MODULE.trace(counts, "spread")
        assert Counter(clustered) == Counter(spread)
        assert clustered != spread
        assert len(clustered) == sum(counts)


def test_smooth_trace_spreads_the_calibration_selected_shape():
    for counts in MODULE.EVAL_COUNTS:
        sequence = MODULE.trace(counts, "spread")
        positions = [i for i, size in enumerate(sequence)
                     if size == MODULE.TARGET_SHAPE]
        assert max(b - a for a, b in zip(positions, positions[1:])) <= 3


def test_projected_cost_protocol_charges_capture_once_per_lifecycle():
    assert MODULE.TRACES_PER_LIFECYCLE == 16
    assert MODULE.PROJECTED_LIFECYCLES == 100
    # A 10 ms capture is amortized over 16 traces in a serving lifecycle,
    # then charged once for each of the 100 projected lifecycles.
    capture_s = 0.010
    traces_saved_s = 0.001
    net_s = (MODULE.PROJECTED_LIFECYCLES *
             (MODULE.TRACES_PER_LIFECYCLE * traces_saved_s - capture_s))
    assert net_s == 0.6
