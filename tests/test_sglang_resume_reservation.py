from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_sglang_stage2_resume_reservation import FAMILIES, PENALTY_MS, REPEATS, assess, measure


def test_background_hold_is_charged_from_intended_arrival():
    unit = 1_000_000

    def request(sent, first, last):
        return dict(submitted_ns=sent * unit, first_ns=first * unit, last_ns=last * unit,
                    completed_ns=last * unit, max_stream_gap_ms=20)

    rows = {"first": request(10, 18, 20), "resume": request(150, 164, 180),
            "final": request(180, 190, 191), "long": request(0, 5, 300),
            "background": request(165, 176, 240)}
    measured = measure(rows, "reserve")
    assert measured["shape_valid"]
    assert measured["background_submit_lag_ms"] == 85
    assert measured["background_ttft_ms"] == 96
    assert measured["background_total_ms"] == 160
    assert measured["workflow_ms"] == 181


def test_check_keeps_small_gain_and_background_regression_separate():
    keep = dict(workflow_ms=200, slo=True, shape_valid=True, **dict.fromkeys(PENALTY_MS, 10))
    pairs = [
        {"family": family, "trial": trial, "mismatch": [],
         "metrics": {"keep": dict(keep), "repeat_keep": dict(keep), "reserve": keep | {"workflow_ms": 185}}}
        for family in range(len(FAMILIES)) for trial in range(REPEATS)
    ]
    assert assess(pairs)["0"]["passed"]
    drift = deepcopy(pairs)
    drift[0]["metrics"]["repeat_keep"]["workflow_ms"] = 184
    assert not assess(drift)["0"]["checks"]["gain_above_null"]
    pairs[0]["metrics"]["reserve"]["background_ttft_ms"] += PENALTY_MS["background_ttft_ms"] + 1
    assert not assess(pairs)["0"]["checks"]["background_noninferiority"]
    assert not assess(pairs[1:])["0"]["passed"]
