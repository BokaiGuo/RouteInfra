#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Move a background gate across resume release, without changing total work."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from threading import Event
import time

from run_sglang_priority_kv_mechanisms import dump, generate, run
from run_sglang_priority_parity import MODES

TOOL_S = .95
CONTENDER_S = .77
GATE_S = {"claimed": .02, "waiting": .65}
FAMILIES = ((336, 240, 208, 12), (656, 280, 384, 20))
SLO_MS = {"batch": 5600, "contender": 2500}


def sleep_until(anchor, offset):
    time.sleep(max(0, offset - (time.monotonic_ns() - anchor) / 1e9))


def replay(port, token, family, boundary, priority):
    length, long_count, resume_len, resume_count = family
    with ThreadPoolExecutor(4) as pool:
        active = Event()
        long = pool.submit(generate, port, token, length, long_count, 0, active)
        if not active.wait(timeout=10):
            raise RuntimeError("long decoder did not start")
        target = generate(port, token + 1, 128, 1, 10)
        anchor = target["completed_ns"]
        sleep_until(anchor, GATE_S[boundary])
        gate = pool.submit(generate, port, token + 2, length, 40, 0)
        sleep_until(anchor, CONTENDER_S)
        contender = pool.submit(generate, port, token + 3, length, 112, 0)
        sleep_until(anchor, TOOL_S)
        resume = pool.submit(generate, port, token + 4, resume_len, resume_count, priority)
        return {"long": long.result(), "target": target, "gate": gate.result(),
                "contender": contender.result(), "resume": resume.result()}


def metrics(rows, boundary):
    def ms(end, start):
        return (end - start) / 1e6

    res, contender, gate, long = (rows[r] for r in ("resume", "contender", "gate", "long"))
    due = rows["target"]["completed_ns"] + round(TOOL_S * 1e9)
    sent = res["submitted_ns"]
    gate_active = gate["first_ns"] < sent < gate["last_ns"]
    contender_active = contender["first_ns"] < sent < contender["last_ns"]
    waiting = contender["submitted_ns"] < sent < contender["first_ns"]
    injection_lag = ms(sent, due)
    valid = (long["first_ns"] < sent < long["last_ns"]
             and contender["submitted_ns"] < sent and 0 <= injection_lag <= 10
             and ((contender_active and gate["completed_ns"] < sent) if boundary == "claimed"
                  else (gate_active and waiting)))
    batch = ms(max(r["completed_ns"] for r in rows.values()), min(r["submitted_ns"] for r in rows.values()))
    return {"valid": valid, "claimed_at_release": contender_active, "waiting_at_release": waiting,
            "resume_before_contender": res["first_ns"] < contender["first_ns"],
            "release_to_first_ms": ms(res["first_ns"], due), "injection_lag_ms": injection_lag,
            "path_ms": ms(res["completed_ns"], rows["target"]["submitted_ns"]),
            "batch_ms": batch, "contender_ttft_ms": contender["ttft_ms"],
            "slo": batch <= SLO_MS["batch"] and contender["ttft_ms"] <= SLO_MS["contender"]}


def summarize(pairs):
    summary = {}
    for phase in GATE_S:
        expected = [p["metrics"][phase] for p in pairs]
        valid = [arms for arms in expected if all(row["valid"] for row in arms.values())]
        summary[phase] = {
            "total_pairs": len(expected), "valid_pairs": len(valid),
            "valid_order_flips": sum(not a[0]["resume_before_contender"] and a[10]["resume_before_contender"]
                                     for a in valid),
            "all_slo_passes": sum(row["slo"] for a in expected for row in a.values()),
            "valid_pair_median_savings_ms": {
                field: median(a[0][field] - a[10][field] for a in valid) if valid else None
                for field in ("release_to_first_ms", "path_ms", "batch_ms", "contender_ttft_ms")
            },
        }
    summary["all_cell_token_disagreement_roles"] = sum(len(p["mismatch_roles"]) for p in pairs)
    return summary


def collect(port, out):
    pairs = []
    for i, family in enumerate(FAMILIES):
        for repeat in range(2):
            order = [("claimed", 0), ("waiting", 10), ("waiting", 0), ("claimed", 10)]
            if (i + repeat) % 2:
                order.reverse()
            token = 32000 + i*128 + repeat*8
            arms = {phase: {} for phase in GATE_S}
            for phase, priority in order:
                arms[phase][priority] = replay(port, token, family, phase, priority)
            pairs.append({"family": i, "repeat": repeat, "order": order, "arms": arms,
                          "metrics": {phase: {p: metrics(r, phase) for p, r in values.items()}
                                      for phase, values in arms.items()},
                          "mismatch_roles": sorted(role for role in arms["claimed"][0]
                                                   if len({r[role]["output_digest"]
                                                           for v in arms.values() for r in v.values()}) != 1)})
            dump(out / "pairs.json", pairs)
    result = summarize(pairs)
    dump(out / "summary.json", result)
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18797)
    parser.add_argument("--ready-timeout", type=float, default=120)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True)
    dump(args.out_dir / "protocol.json", {"tool_s": TOOL_S, "contender_release_s": CONTENDER_S,
         "gate_release_s": GATE_S, "families": FAMILIES, "slo_ms": SLO_MS, "repeats": 2,
         "resume_priorities": [0, 10], "injection_lag_max_ms": 10})
    print("Fixed tool wait and contender arrival; cross the slot-claim boundary using gate timing.", flush=True)
    run(args, args.out_dir / "engine", dtype="bfloat16",
        extra_args=MODES["deterministic_triton_bf16"], priority_collect=collect)


if __name__ == "__main__":
    main()
