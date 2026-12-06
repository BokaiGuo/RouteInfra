from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_sglang_retention_horizon_short_pressure import (
    CYCLES,
    LENGTHS,
    PRESSURE_LENGTHS,
    ROOT_BASE,
    schedule,
)


def test_short_pressure_keeps_four_windows_and_fresh_target_families():
    assert LENGTHS == (1968, 2000)
    assert all(a < length and b < length for length in LENGTHS for a, b in PRESSURE_LENGTHS)
    assert len(PRESSURE_LENGTHS) == CYCLES == 4
    assert all(a > next_a and b > next_b
               for (a, b), (next_a, next_b) in zip(PRESSURE_LENGTHS, PRESSURE_LENGTHS[1:]))
    for length in LENGTHS:
        trace = list(schedule(length, ROOT_BASE))
        assert len(trace) == 1 + 4 * CYCLES
        assert [phase for phase, _, _ in trace].count("prime") == 1
        assert sum(phase.endswith("/target") for phase, _, _ in trace) == CYCLES
        assert all(trace[i + 1][2] < length and trace[i + 2][2] < length
                   for i in range(1, len(trace), 4))


def test_pressure_prefixes_are_new_per_window_but_peer_reuses_same_prefix():
    trace = list(schedule(LENGTHS[0], ROOT_BASE))
    pressure_ids = [token for phase, token, _ in trace if phase.endswith("/pressure_a")
                    or phase.endswith("/pressure_b")]
    assert len(set(pressure_ids)) == 2 * CYCLES
    for cycle in range(CYCLES):
        rows = {phase.rsplit("/", 1)[-1]: (token, length)
                for phase, token, length in trace if phase.startswith(f"{cycle}/")}
        assert rows["pressure_b"] == rows["peer"]
