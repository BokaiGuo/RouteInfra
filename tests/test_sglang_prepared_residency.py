from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_sglang_prepared_residency import (
    LENGTHS, ORDERS, PROCESSES, QUARTETS, assess, check_profile,
)


def sample(state):
    step = dict(due_ns=0, submitted_ns=0, first_ns=500_000, completed_ns=1_000_000,
                output_digest="same", cached_tokens=max(LENGTHS), token=54800)
    return dict(state=state, score=[step.copy(), step.copy()], prep=[step | {"completed_ns": 0}],
                score_ms=10 + 7 * (state == "host"), prep_wall_ms=450,
                prep_active_ms=40, flush_ms=1)


def samples():
    return [
        {f"{length}/{q}/{i}": sample(state)
         for length in LENGTHS for q in range(QUARTETS)
         for i, state in enumerate(ORDERS[(p + q) % 2])}
        for p in range(PROCESSES)
    ]


def test_witness_checks_hot_followup_and_rejects_prefix_miss():
    rows = {"1616/0/0": sample("host"), "1616/0/1": sample("gpu")}
    copies = {f"{key}/{i}": {"bytes": 8192 if row["state"] == "host" and i == 0 else 0}
              for key, row in rows.items() for i in range(2)}
    coverage = dict.fromkeys(copies, 1)
    assert check_profile(rows, copies, coverage)
    assert not check_profile(rows, copies, {})
    copies["1616/0/0/1"]["bytes"] = 8192
    assert not check_profile(rows, copies, coverage)
    copies["1616/0/0/1"]["bytes"] = 0
    rows["1616/0/0"]["score"][0]["cached_tokens"] = 0
    assert not check_profile(rows, copies, coverage)


def test_process_floor_and_identical_scored_schedule_are_hard_gates():
    rows = samples()
    assert all(cell["passed"] for cell in assess(rows).values())
    rows[0][f"{LENGTHS[0]}/0/0"]["score_ms"] += 40
    cell = assess(rows)[LENGTHS[0]]
    assert cell["floor_ms"] == 10
    assert not cell["passed"]
    rows = samples()
    rows[0][f"{LENGTHS[0]}/0/0"]["score"][1]["token"] += 1
    assert not assess(rows)[LENGTHS[0]]["passed"]
    rows = samples()
    rows[0][f"{LENGTHS[0]}/0/0"]["prep"][-1]["completed_ns"] = 1
    assert not assess(rows)[LENGTHS[0]]["passed"]
