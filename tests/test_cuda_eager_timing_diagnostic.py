from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_cuda_eager_timing_diagnostic as diagnostic


def test_sampling_is_reproducible_and_covers_each_stratum():
    slots = diagnostic.sample_slots(67, 3)
    assert slots == diagnostic.sample_slots(67, 3)
    assert [s // diagnostic.STRIDE for s in slots] == [0, 1, 2]
    assert slots[-1] < 67


def test_phase_labels_do_not_conflate_fence_and_device():
    assert diagnostic.classify([100, 4900, 0, 0, 400]) == "host_fence"
    assert diagnostic.classify([4900, 100, 0, 0, 400]) == "host_submit"
    assert diagnostic.classify([1000, 4000, 0, 0, 4500]) == "stream_span"
    assert diagnostic.classify([100, 200, 0, 0, 0]) == "sample_not_resolved"
    assert diagnostic.classify([2500, 2500, 0, 0, 2300]) == "mixed"


def test_overhead_is_signed_and_balanced():
    cells = [{"service_s": 10 + i, "p99_submit_lag_s": 0,
              "p99_from_due_s": 0, "additional_allocated_bytes": 0}
             for i in range(4)]
    for i in (1, 2):
        cells[i]["telemetry"] = {}
        cells[i]["service_s"] += 2
    assert diagnostic.overhead(cells) == 2
    cells[1]["p99_from_due_s"] = 1
    assert diagnostic.overhead(cells) is None
