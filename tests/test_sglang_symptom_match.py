from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_sglang_symptom_match import assess, COUNTS, LENGTHS, queue_times


def test_queue_join_converts_units_and_rejects_duplicate_ids():
    msg = "Req Time Stats(rid=test, type=unified): queue_duration=250us, forward_duration=1ms"
    assert queue_times(msg) == {"test": .25}
    with pytest.raises(ValueError, match="duplicate"):
        queue_times(f"{msg}\n{msg}")


def test_match_needs_both_mechanisms_and_all_three_samples():
    common = {"output_digest": "same", "lag_ms": .1, "h2d_bytes": 0}
    a, small, large = {}, {}, {}
    for i in range(3):
        for c in COUNTS:
            for p in (0, 10):
                a[f"a-{c}-{i}-{p}"] = common | {
                    "queue_ms": 12 if p == 0 else 2, "release_ms": 26,
                    "both_active": True, "competitor_submitted_first": True, "competitor_first": p == 0}
        for n in LENGTHS:
            k = f"b-{n}-{i}"
            large[k] = common | {"queue_ms": .3, "release_ms": 20}
            small[k] = large[k] | {"h2d_bytes": 100000, "release_ms": 24}
            small[k+"-hot"] = large[k+"-hot"] = common.copy()
    assert len(assess(a, small, large)["calibration_matches"]) == len(COUNTS) * len(LENGTHS)
    small[f"b-{LENGTHS[0]}-2"]["release_ms"] = 40
    small[f"b-{LENGTHS[1]}-2"]["h2d_bytes"] = 0
    assert assess(a, small, large)["calibration_matches"] == []
