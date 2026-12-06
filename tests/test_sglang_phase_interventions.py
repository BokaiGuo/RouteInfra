from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_sglang_phase_interventions import RESUME_NS, ROUND_COUNT, audit_a, first_difference, landmarks
from run_sglang_readback_dose import replay


def test_a_same_priority_and_cross_priority_are_separate():
    rows = {}
    for attempt, priority in enumerate((0, 10, 10, 0)):
        long = [10, 20, 30 + (priority == 10)]
        rows[f"a-1808-0-{priority}-{attempt}"] = dict(
            valid=True, witness_to_submit_ms=1, target_first=priority == 10,
            background_ids=[[10], long], signature=[str(long)])
    pairs = audit_a(rows)
    assert len(pairs) == 6
    assert [p["background_first_diff"] for p in pairs if p["same_priority"]] == [[None, None]] * 2
    assert all(p["background_first_diff"] == [None, 2] for p in pairs if not p["same_priority"])
    assert first_difference([1], [1, 2]) == 1


def test_landmarks_separate_shift_in_submission_from_shift_in_service():
    def event(ns):
        return dict(submitted_ns=ns, first_ns=ns + 5_000_000, completed_ns=ns + 6_000_000)

    row = dict(phases={}, resumes={})
    for i in range(ROUND_COUNT):
        row["phases"][f"{i}/0"] = {"completed_ns": 80_000_000}
        row["phases"][f"{i}/1"] = event(105_000_000)
        row["phases"][f"{i}/2"] = event(111_000_000)
        row["resumes"][str(i)] = event(80_000_000 + RESUME_NS)
    assert landmarks(row)[0]["pressure_submit_ms"] == 25
    assert landmarks(row)[0]["pressure_complete_ms"] == 31
    assert landmarks(row)[0]["resume_first_ms"] == 5
    with pytest.raises(ValueError, match="prime first"):
        replay(0, 0, 0, 0, pressure_delay_ns=1)
