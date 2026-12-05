import importlib.util
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / (
    "audit_cuda_attention_lifetime_policy.py"
)
SPEC = importlib.util.spec_from_file_location("lifetime_policy_audit", MODULE_PATH)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def row(family, pattern, seed, profits):
    frontier = [
        {"trace_reuses": index + 1, "net_saving_s": value, "gate_pass": True}
        for index, value in enumerate(profits)
    ]
    return {
        "family": family, "pattern": pattern, "seed": seed,
        "contrasts": {
            "fixed": {"eligible": True, "reuse_frontier": frontier}
        },
    }


def test_threshold_is_selected_only_from_calibration_family():
    cells = {
        (0, "clustered", 1): row(0, "clustered", 1, [-.1, .1, .2, .3]),
        (0, "spread", 1): row(0, "spread", 1, [-.2, .1, .2, .3]),
        (1, "clustered", 1): row(1, "clustered", 1, [.5, .5, .5, .5]),
    }
    assert audit.calibration_threshold(cells) == 2


def test_heldout_report_separates_missed_value_and_false_capture():
    cells = {
        (family, "clustered", seed): row(
            family, "clustered", seed,
            [.2] * 8 if family == 1 else [-.1] * 7 + [.3],
        )
        for family in (1, 2) for seed in (1, 2)
    }
    result = audit.evaluate(cells, threshold=2, heldout_families=(1, 2))
    h1 = result["horizons"]["1"]
    h2 = result["horizons"]["2"]
    h8 = result["horizons"]["8"]
    assert h1["policy"] == "eager"
    assert h1["missed_profitable_opportunities"] == 2
    assert h2["policy"] == "fixed_graph"
    assert h2["false_graph_choices"] == 2
    assert h8["false_graph_choices"] == 0
    assert h8["mean_policy_net_saving_s"] == pytest.approx(.25)
