from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_sglang_priority_parity import summarize


def state(outputs):
    replays = []
    for p, queued_output in zip((0, 10, 10, 0), outputs, strict=True):
        roles = {
            "running0": {"first_ns": 10, "last_ns": 60},
            "running1": {"first_ns": 15, "last_ns": 80},
            "queued": {"submitted_ns": 20, "first_ns": 75, "ttft_ms": 55},
            "target": {"submitted_ns": 25, "first_ns": 65 if p else 85, "ttft_ms": 40 if p else 60},
        }
        for row in roles.values():
            row["output_digest"] = "fixed"
        roles["queued"]["output_digest"] = queued_output
        replays.append({"priority": p, "requests": roles})
    return {"family": 0, "trial": 0, "replays": replays}


def test_parity_distinguishes_stable_policy_shift_from_repeat_noise():
    stable = summarize([state(["a", "b", "b", "a"])])
    assert stable["stable_cross_priority_disagreements"]["queued"] == 1
    assert stable["within_priority_disagreements"]["0"]["queued"] == 0
    assert stable["valid_overlap_replays"] == 4
    assert stable["reordered_states"] == 1
    assert stable["effects"][0]["target_savings_ms"] == 20
    noisy = summarize([state(["a", "b", "b", "b"])])
    assert noisy["stable_cross_priority_disagreements"]["queued"] == 0
    assert noisy["any_disagreement"]["queued"] == 1
    assert noisy["within_priority_disagreements"]["0"]["queued"] == 1


def test_parity_rejects_missing_repetition():
    partial = state(["a", "a", "a", "a"])
    partial["replays"].pop()
    with pytest.raises(ValueError, match="two observations"):
        summarize([partial])
