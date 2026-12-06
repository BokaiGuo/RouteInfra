from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_sglang_retention_horizon import CYCLES, MS, TICK_MS, audit, schedule, witness


def trial(arm):
    steps = {}
    for i, (phase, token, length) in enumerate(schedule(1920, 61000)):
        due = i * TICK_MS * MS
        cost = 10 + 3 * (phase.endswith("/target") and arm == "host")
        steps[phase] = dict(token=token, length=length, due_ns=due, submitted_ns=due,
                            first_ns=due + MS, completed_ns=due + cost * MS,
                            output_digest=str(token), cached_tokens=length - 16)
    return dict(arm=arm, steps=steps, fee_ms=1 if arm == "gpu" else 0)


def test_one_fee_and_same_arm_noise_for_both_horizons():
    order = ("host", "gpu", "gpu", "host")
    rows = [trial(arm) for arm in order]
    result = audit(rows, order)
    assert result["valid"]
    assert result["net_ms"] == {1: [2, 2], CYCLES: [11, 11]}
    assert result["null_ms"][CYCLES] == [0, 0]
    rows[1]["steps"]["0/peer"]["output_digest"] = "mismatch"
    assert not audit(rows, order)["valid"]


def test_witness_requires_all_target_readbacks_and_no_peer_readback():
    rows = {arm: trial(arm) for arm in ("host", "gpu")}
    copies = {f"{arm}/{phase}": {"bytes": 200 << 20 if arm == "host" and phase.endswith("/target") else 0}
              for arm, row in rows.items() for phase in row["steps"] if phase != "prime"}
    coverage = dict.fromkeys(copies, 1)
    assert witness(rows, copies, coverage)
    copies["gpu/2/peer"]["bytes"] = 200 << 20
    assert not witness(rows, copies, coverage)
