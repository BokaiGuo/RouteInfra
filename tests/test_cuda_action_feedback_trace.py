from collections import Counter
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_cuda_action_feedback_trace as experiment


@pytest.mark.parametrize("family", range(len(experiment.FAMILIES)))
def test_siblings_preserve_marginals_but_change_residency(family):
    a = experiment.trace(family, "clustered")
    b = experiment.trace(family, "spread")
    assert Counter(a) == Counter(b)
    assert a != b
    counts = []
    for sequence in (a, b):
        state = experiment.Residency("early")
        counts.append(Counter(state.step(i, shape)[0] for i, shape in enumerate(sequence)))
    assert counts[0]["capture"] == 4
    # One initial eager, plus two blocked slots at each of three boundaries.
    assert counts[0]["eager"] == 7
    assert counts[0]["replay"] == len(a) - 11
    assert counts[1] == {"eager": len(b)}


def test_live_slot_cannot_be_replaced_and_expiry_is_exact():
    state = experiment.Residency("early")
    assert [state.step(i, s) for i, s in enumerate((16, 16, 24, 24, 24))] == [
        ("eager", False), ("capture", False), ("eager", False),
        ("eager", False), ("capture", True),
    ]


def receipt(service=1.0, p99=0.001, memory=0):
    return {"correct": True, "service_s": service, "p99_s": p99,
            "peak_extra_allocated_bytes": memory, "counts": {}}


def test_confirmation_fails_closed_even_when_faster():
    parent = receipt()
    assert experiment.grade(receipt(0.9), parent, [1.0, 2.0])
    assert not experiment.grade(receipt(0.99), parent, [1.0, 2.0])
    assert not experiment.grade(receipt(0.1, p99=1), parent, [1.0])
    assert not experiment.grade(receipt(0.1, memory=2**30), parent, [1.0])
    assert not experiment.grade({"correct": False}, parent, [1.0])
    assert not experiment.grade(receipt(0.1), parent, [31.0])


def test_failed_performance_gate_does_not_hide_measured_information():
    text = experiment.feedback_text(receipt(), receipt(1.05, p99=1))
    assert "gate fail" in text
    assert "-050000" in text
