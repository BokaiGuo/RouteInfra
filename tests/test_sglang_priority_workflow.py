from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_sglang_priority_workflow import audit

MS = 1_000_000


def arm(elevated=False):
    specs = {
        "running0": (0, 10, 500),
        "running1": (0, 10, 900),
        "queued": (20, 530 if elevated else 510, 1100),
        "target": (45, 520 if elevated else 910, 521 if elevated else 911),
        "resume": (541 if elevated else 931, 920 if elevated else 1110, 960 if elevated else 1160),
    }
    return {key: {"submitted_ns": sent * MS, "first_ns": first * MS,
                  "last_ns": end * MS - 1, "completed_ns": end * MS,
                  "ttft_ms": first - sent, "output_digest": key}
            for key, (sent, first, end) in specs.items()}


def test_gate_checks_other_requests_and_both_arms():
    keep, high = arm(), arm(True)
    assert audit(keep, high)["pass"]
    wrong = deepcopy(high)
    wrong["running0"]["output_digest"] = "different"
    assert audit(keep, wrong)["token_mismatch"] == ["running0"]
    assert not audit(keep, wrong)["pass"]
    late = deepcopy(keep)
    late["queued"]["completed_ns"] = 4500 * MS
    assert audit(late, high)["violations"] == {"keep": ["batch_completion_ms"], "priority": []}
    assert not audit(late, high)["pass"]


def test_faster_first_token_cannot_hide_slower_continuation():
    keep, high = arm(), arm(True)
    high["resume"]["completed_ns"] = 1300 * MS
    record = audit(keep, high)
    assert record["ttft_savings_ms"] > 0 > record["path_savings_ms"]
    assert not record["pass"]
