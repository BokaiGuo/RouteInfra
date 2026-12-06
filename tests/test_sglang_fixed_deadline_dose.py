from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_sglang_fixed_deadline_dose import FULL, LENGTHS, POOLS, TRIALS, assess


def fixture(*, prefix_penalty=0, suffix_penalty=4, process_drift=0):
    stages = []
    profiles = {pool: {f"{length}/0/{i}": {"bytes": int(pool == 4096)}
                       for length in LENGTHS for i in range(FULL)} for pool in set(POOLS)}
    for period, pool in enumerate(POOLS):
        step_end = 0
        steps = []
        for i in range(FULL):
            penalty = (prefix_penalty if i < 3 else suffix_penalty) if pool == 4096 else 0
            step_end += (400 + penalty + (process_drift if period == 3 else 0)) * 1_000_000
            output = dict(ttft_ms=10, submitted_ns=step_end - 10_000_000,
                          completed_ns=step_end, first_ns=step_end, output_digest="same")
            steps.append(dict(due_ns=step_end - 10_000_000,
                              prime=output, first=output, resume=output,
                              pressure=output | {"completed_ns": step_end - 11_000_000}))
        stages.append({f"{length}/{t}": {"start_ns": 0, "rounds": steps}
                       for length in LENGTHS for t in range(TRIALS)})
    return stages, profiles


def test_cumulative_gain_must_replicate_beyond_the_same_pool_floor():
    for result in assess(*fixture()).values():
        assert result["prefix_gains_ms"] == [0, 0]
        assert result["extra_round_gains_ms"] == [24, 24]
        assert result["passed"]
    assert all(not r["passed"] for r in assess(*fixture(process_drift=5)).values())


def test_prefix_gain_does_not_count_as_a_dose_response():
    for result in assess(*fixture(prefix_penalty=8, suffix_penalty=0)).values():
        assert result["full_gains_ms"] == [24, 24]
        assert result["extra_round_gains_ms"] == [0, 0]
        assert not result["passed"]
