from io import StringIO
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_sglang_event_and_dose import DOSES, LENGTHS, TRIALS, assess_b, assess_replication, wait_queue


def test_event_witness_requires_both_running_and_one_queued():
    log = StringIO("Decode batch. #running-req: 1, #queue-req: 1,\n"
                   "Decode batch. #running-req: 2, #queue-req: 0,\n"
                   "Decode batch. #running-req: 2, #queue-req: 1,\n")
    witness, _ = wait_queue(log)
    assert "#running-req: 2, #queue-req: 1," in witness
    with pytest.raises(TimeoutError):
        wait_queue(StringIO(), timeout=0)


def test_whole_workflow_interaction_competes_with_observed_null():
    def period(increment):
        return {f"{length}-{i}-{d}": {
            "workflow_ms": 200 + bool(d) * increment,
            "phases": {"prime": {"output_digest": "fixed"}},
            "resumes": {"end": {"output_digest": "fixed", "resume_ms": 20}},
        } for length in LENGTHS for i in range(TRIALS) for d in DOSES}

    stages = [period(20), period(2), period(2), period(19)]
    assert all(result["passed"] for result in assess_b(stages).values())
    stages[-1] = period(5)
    result = assess_b(stages)[LENGTHS[0]]
    assert result["floor_ms"] == 15
    assert not result["passed"]


def test_late_queue_requires_consecutive_witnesses():
    queued = "Decode batch. #running-req: 2, #queue-req: 1,\n"
    empty = "Decode batch. #running-req: 2, #queue-req: 0,\n"
    with pytest.raises(TimeoutError):
        wait_queue(StringIO(queued + empty + queued), timeout=.005, steps=2)
    assert wait_queue(StringIO(queued + empty + queued + queued), steps=2)[0] == queued.strip()


def test_replication_requires_all_blocks_to_exceed_between_process_noise():
    def period(delta):
        return {f"{length}-{t}-{d}": {
            "workflow_ms": 200 + bool(d) * delta,
            "phases": {"prime": {"output_digest": "fixed"}},
            "resumes": {"end": {"output_digest": "fixed", "resume_ms": 20}},
        } for length in LENGTHS for t in range(4) for d in DOSES}

    a = list(map(period, (20, 2, 2, 19)))
    b = list(map(period, (21, 2, 2, 20)))
    assert all(r["passed"] for r in assess_replication([a, b]).values())
    b[-1] = period(8)
    result = assess_replication([a, b])[LENGTHS[0]]
    assert result["floor_ms"] == 13
    assert not result["passed"]
