from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_sglang_readback_dose import DOSES, REPEATS, ROUNDS, assess, mechanism


def test_profile_requires_positive_only_for_pressured_small_pool_resumes():
    zero = {f"{d}/{i}": {"bytes": 0} for d in DOSES for i in range(ROUNDS)}
    positive = {k: {"bytes": 4096 if k.startswith("4/") else 0} for k in zero}
    assert mechanism(positive, zero)
    assert not mechanism(zero, zero)
    assert not mechanism(positive, positive)


def test_interaction_removes_dose_independent_pool_advantage():
    def phase(base, add):
        return {d: [dict(workflow_ms=base + (add if d else 0), phases={},
                         resumes={"0": dict(resume_ms=20, output_digest="equal")})
                    for _ in range(REPEATS)] for d in DOSES}

    phases = [phase(100, 12), phase(97, 4), phase(98, 5), phase(101, 13)]
    result = assess(phases, (0, 1, 1, 0))
    assert result["interaction_ms"] == [8, 8]
    assert result["same_pool_interaction_ms"] == {4096: -1, 8192: -1}
    assert result["parity"] and result["slo"]
