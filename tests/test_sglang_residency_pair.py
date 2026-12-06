from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_sglang_residency_pair import LENGTHS, ORDERS, ROLES, ROUNDS, assess, check_profile


def workflow(state, time_ms, *, cached=1600):
    return {"state": state, "workflow_ms": time_ms, "rounds": [
        [dict(role=role, output_digest=str(role), due_ns=0, submitted_ns=0, first_ns=2_000_000,
              cached_tokens=cached) for role in ROLES[state]] for _ in range(ROUNDS)]}


def test_profile_rejects_recomputation_and_incomplete_copy_evidence():
    rows = {"1552/0/0": workflow("host", 1500), "1552/0/1": workflow("gpu", 1450)}
    copies = {f"1552/0/{arm}/{i}": {"bytes": 1024 if arm == 0 else 0}
              for arm in range(2) for i in range(ROUNDS)}
    assert check_profile(rows, copies)
    assert not check_profile(rows, {})
    rows["1552/0/0"]["rounds"][0][-1]["cached_tokens"] = 0
    assert not check_profile(rows, copies)


def test_same_state_drift_can_block_positive_pairs():
    stages = [{f"{length}/{block}/{i}": workflow(state, 1450 + 10 * (state == "host"))
               for length in LENGTHS for block in range(2)
               for i, state in enumerate(ORDERS[(process + block) % 2])} for process in range(2)]
    for stage in stages:
        for row in stage.values():
            for step in row["rounds"]:
                step[-1]["cached_tokens"] = 1792
    assert all(r["passed"] for r in assess(stages).values())
    stages[0][f"{LENGTHS[0]}/0/0"]["workflow_ms"] += 20
    result = assess(stages)[LENGTHS[0]]
    assert result["floor_ms"] == 20
    assert not result["passed"]
