from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_sglang_cutover_confirmation import LENGTHS, ORDERS, REPEATS, assess_family, confirm


def rows(elapsed, digest="same"):
    return [dict(workflow_ms=elapsed, resume_ms=20,
                 phases=[dict(output_digest=digest)]) for _ in range(REPEATS)]


def test_both_presentation_orders_use_the_same_treatment_contrast():
    for order, values in zip(ORDERS, ((104, 101, 102, 106), (101, 104, 106, 102)), strict=True):
        result = assess_family(order, [rows(t) for t in values])
        assert result["direction_savings_ms"] == [3, 4]
        assert result["balanced_savings_ms"] == 3.5
        assert result["same_pool_drift_ms"] == {4096: -2, 8192: -1}


def test_confirmation_excludes_unstable_direction_and_failed_contracts():
    family = assess_family(ORDERS[0], [rows(t) for t in (104, 101, 102, 106)])
    blocks = [dict(family, length=length) for length in LENGTHS]
    blocks[0]["direction_savings_ms"] = [2, 4]  # equality is not a pass
    assert confirm(blocks)["confirmed"]
    blocks[1]["slo"] = False
    assert not confirm(blocks)["confirmed"]
    bad = assess_family(ORDERS[0], [rows(104), rows(101), rows(102, "different"), rows(106)])
    assert not bad["parity"]
