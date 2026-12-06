from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_sglang_matched_action_screen import LENGTHS, OFFSETS, POOLS, ROUNDS, assess


def inputs(*, kv_workflow_gain=20, kv_symptom=60, background_penalty=0):
    stages = []
    for pool in POOLS:
        rows = {}
        for length in LENGTHS:
            for offset in OFFSETS:
                near = offset != OFFSETS[0]
                press = dict(output_digest="ok", ttft_ms=20 + (background_penalty if not near else 0),
                             submitted_ns=1, completed_ns=120 if near else 80)
                resume = dict(output_digest="ok", submitted_ns=100, first_ns=100 + 1_000_000 *
                              (60 if near else kv_symptom if pool == 4096 else 40))
                rows[f"{length}/{offset}"] = {
                    "workflow_ms": 500 + (40 if near else kv_workflow_gain if pool == 4096 else 0),
                    "rounds": [dict(prime=press, first=press, pressure=press, resume=resume, due_ns=100)] * ROUNDS}
        stages.append(rows)
    profiles = {pool: {f"{length}/{offset}/{r}": dict(bytes=4096 if pool == 4096 else 0)
                      for length in LENGTHS for offset in OFFSETS for r in range(ROUNDS)}
                for pool in set(POOLS)}
    return stages, profiles


def test_match_cannot_substitute_for_whole_workflow_gain():
    assert all(r["matched_action_pair"] for r in assess(*inputs()).values())
    results = assess(*inputs(kv_workflow_gain=1))
    assert all(r["pressure"][-90]["matched"] and not r["matched_action_pair"] for r in results.values())


def test_positive_actions_cannot_substitute_for_matched_symptoms_or_background_slo():
    results = assess(*inputs(kv_symptom=80))
    assert all(r["kv"]["passes"] and r["pressure"][-90]["passes"] and not r["matched_action_pair"]
               for r in results.values())
    assert all(not r["pressure"][-90]["passes"] for r in assess(*inputs(background_penalty=10)).values())
