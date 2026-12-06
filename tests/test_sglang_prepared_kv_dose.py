from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_sglang_prepared_kv_dose import BLOCKS, LENGTHS, PROCESSES, assess, check_profile, order


def row(arm):
    step = dict(due_ns=0, submitted_ns=0, first_ns=0, completed_ns=0,
                cached_tokens=max(LENGTHS), token=54000, output_digest="a")
    pair = [step, step | {"token": 54001, "output_digest": "b"}]
    return dict(arm=arm, prep=[step] * 4, extra=pair if arm == 3 else [], score=pair,
                score_ms=20 + 7 * (arm if arm != 3 else 0), extra_ms=20 if arm == 3 else 0)


def test_profile_must_witness_each_position_and_prefetch():
    rows = {f"1632/0/{arm}": row(arm) for arm in range(4)}
    copies = {f"{key}/{phase}/{i}": {"bytes": 8192 if (
        phase == "extra" or r["arm"] == 2 or (r["arm"] == 1 and i == 1)) else 0}
        for key, r in rows.items() for phase in ("score", "extra")
        for i, _ in enumerate(r[phase])}
    coverage = dict.fromkeys(copies, 1)
    assert check_profile(rows, copies, coverage)
    copies["1632/0/1/score/0"]["bytes"], copies["1632/0/1/score/1"]["bytes"] = 8192, 0
    assert not check_profile(rows, copies, coverage)


def test_total_pass_does_not_imply_each_step_and_prefetch_is_billed():
    stages = [{f"{length}/{block}/{i}": row(arm)
               for length in LENGTHS for block in range(BLOCKS)
               for i, arm in enumerate(order(process, block))} for process in range(PROCESSES)]
    result = assess(stages)[LENGTHS[0]]
    assert result["total_pass"] and result["dose_pass"]
    assert result["processes"][0]["prefetch_charged_ms"] == -6
    for r in stages[0].values():
        if r["arm"] == 1:
            r["score_ms"] -= 4
    result = assess(stages)[LENGTHS[0]]
    assert result["total_pass"] and not result["dose_pass"]
