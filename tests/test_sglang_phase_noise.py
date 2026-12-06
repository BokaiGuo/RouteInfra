from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_sglang_phase_noise import PARTS, ROUNDS, additive_median, compare_a, wall_parts


def test_phase_partition_leaves_wait_overlap_uncharged():
    def request(s, e):
        return dict(submitted_ns=s * 1_000_000, completed_ns=e * 1_000_000)

    phases, resumes = {}, {}
    for i in range(ROUNDS):
        start = 200 * i
        phases[f"{i}/0"] = request(start + 1, start + 11)
        phases[f"{i}/1"] = request(start + 12, start + 32)
        phases[f"{i}/2"] = request(start + 33, start + 53)
        resumes[str(i)] = request(start + 173, start + 200)
    row = dict(phases=phases, resumes=resumes, workflow_ms=200 * ROUNDS)
    assert wall_parts(row) == dict(prime=10 * ROUNDS, pressure=40 * ROUNDS,
                                  resume=27 * ROUNDS, tool_wait=118 * ROUNDS,
                                  client_gap=5 * ROUNDS)
    resumes["0"] = request(170, 200)
    with pytest.raises(ValueError, match="before"):
        wall_parts(row)


def test_additive_median_preserves_whole_contrast_and_role_attribution():
    vectors = [dict(zip(PARTS, values)) for values in
               [(10, 0, 0, 0, 0), (0, 30, 0, 0, 0), (90, -80, 10, 0, 0), (0, 0, 40, 0, 0)]]
    assert sum(additive_median(vectors).values()) == 25
    rows = {"a-0": {"signature": ["a"] * 5, "valid": True},
            "a-10": {"signature": ["a"] * 4 + ["b"], "valid": True}}
    assert compare_a(rows) == [{"pair": "a", "valid": True, "changed": ["long_background"]}]
