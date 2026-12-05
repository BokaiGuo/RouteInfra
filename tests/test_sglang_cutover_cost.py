from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_sglang_cutover_cost import audit


def row(elapsed, *, resume=20, digest="same"):
    return dict(workflow_ms=elapsed, resume_ms=resume,
                phases=[dict(output_digest=digest)])


def test_net_cost_is_once_and_not_paid_by_keep():
    result = audit([row(490), row(500)], [row(480), row(480)], {"total_ms": 600})
    assert result["workflow_savings_ms"] == [10, 20]
    assert result["point_break_even_workflows"] == 40
    assert result["net_ms"] == {8: -480, 256: 3240}


def test_invalid_target_or_baseline_cannot_supply_net_utility():
    for target in (row(480, resume=101), row(480, digest="different")):
        assert audit([row(500)], [target], {"total_ms": 600})["net_ms"] is None
    result = audit([row(480)], [row(490)], {"total_ms": 600})
    assert result["point_break_even_workflows"] is None
