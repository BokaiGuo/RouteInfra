from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_sglang_resume_priority import compare, metrics


def replay(high=False):
    specs = {
        "running0": (0, 5, 100), "running1": (1, 6, 350),
        "queued": (10, 115, 440), "target": (35, 108, 110),
        "pressure": (119, 375 if high else 355, 500),
        "resume": (190, 355 if high else 445, 460),
    }
    return {r: {"submitted_ns": s*10**6, "first_ns": f*10**6, "last_ns": (c-1)*10**6,
                "completed_ns": c*10**6, "ttft_ms": f-s, "decode_ms": c-f-1, "output_digest": r}
            for r, (s, f, c) in specs.items()}


def test_queue_competition_requires_active_slots_and_same_role_outputs():
    baseline, elevated = replay(), replay(True)
    result = compare(baseline, elevated)
    assert result["zero"]["valid"] and result["high"]["valid"] and result["flipped"]
    assert result["resume_ttft_ms_saved"] == 90
    elevated["pressure"]["output_digest"] = "changed"
    assert compare(baseline, elevated)["mismatches"] == ["pressure"]
    elevated["running1"]["last_ns"] = 170 * 10**6
    assert not metrics(elevated)["valid"]


def test_no_contender_is_not_an_order_flip():
    baseline, elevated = replay(), replay(True)
    baseline.pop("pressure")
    elevated.pop("pressure")
    assert not compare(baseline, elevated)["flipped"]
