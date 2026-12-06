from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_sglang_parent_reconstruction import LENGTHS, ORDER, TRIALS, audit


def make_rows():
    return {
        (mode, arm): {
            f"{state}-{length}-{trial}": {
                "cohort": "paired-tokens", "correct": True, "lag_ms": 1, "cached_tokens": length - 16,
                "parent": {"contender_queued_while_both_decoding": state == "A"},
                "h2d_bytes": 128 if state == "B" and arm != "kv" else 0,
                "queue_ms": 10 if state == "A" else 1, "kernels": 5,
                "release_ms": 20, "workflow_ms": 190 if arm == "kv" else 200,
            }
            for length in LENGTHS for state in ("A", "B") for trial in range(TRIALS)
        }
        for mode in ("plain", "profile") for arm in ORDER
    }


def test_positive_kv_requires_parent_reconstruction_and_gpu_copy_evidence():
    rows = make_rows()
    rid = f"B-{LENGTHS[0]}-0"
    name = f"B-{LENGTHS[0]}"
    assert audit(rows)[name]["kv_positive_after_resolution_gate"]
    rows["profile", "keep-b"][rid]["h2d_bytes"] = 0
    result = audit(rows)[name]
    assert not result["kv_positive_after_resolution_gate"]
    assert "parent_readback_or_profile_coverage" in result["trials"][0]["failures"]


def test_missing_and_noisy_repeats_are_not_dropped():
    rows = make_rows()
    name = f"B-{LENGTHS[0]}"
    del rows["plain", "keep-b"][f"{name}-0"]
    rows["plain", "keep-b"][f"{name}-1"]["workflow_ms"] += 8
    result = audit(rows)[name]
    assert not result["passed"]
    assert len(result["trials"]) == TRIALS
    assert result["trials"][0]["failures"] == ["missing_replay"]
    assert "negative_control_resolution" in result["trials"][1]["failures"]
