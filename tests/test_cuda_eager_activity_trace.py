from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_cuda_eager_activity_trace as activity


def test_decompose_separates_kernel_time_and_prelaunch_starvation():
    kernels = [(10, 15, 1, 7, "a"), (23, 26, 20, 22, "b"),
               (27, 30, 24, 26, "c"), (40, 48, 31, 38, "d")]
    assert activity.decompose(kernels, [(38, 49)]) == {
        "kernel_ns": 19, "gap_ns": 19, "gap_before_launch_ns": 6,
        "launch_api_ns": 17, "launch_span_ns": 37, "sync_api_ns": 11,
    }
    assert activity.decompose(kernels[:-1], [(38, 49)]) is None
    assert activity.decompose(kernels, []) is None
    assert activity.decompose([*kernels[:3], (29, 48, 25, 28, "d")], [(38, 49)]) is None


def test_invalid_profile_remains_unresolved_even_if_trace_exists():
    seg = {"service_ns": 3000, "kernel_ns": 500}
    rows = [{"off": {"valid": True, "segments": [seg, seg]},
             "trace": {"valid": i != 0, "segments": [seg, seg]}}
            for i in range(activity.REPEATS)]
    result = activity.compare(rows, 0)
    assert result[0]["off_range_ns"] == 0
    assert "delta_ns" not in result[0]
