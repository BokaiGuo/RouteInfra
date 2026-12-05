#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Isolate continuation priority at a full, non-preemptive SGLang engine."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from threading import Event
import time

from run_sglang_priority_kv_mechanisms import dump, generate, run
from run_sglang_priority_parity import MODES

FAMILIES = ((304, 56, 56, 224, 12), (608, 80, 72, 352, 20))
WAIT_S = 0.070
SLO_MS = {"batch": 4000, "queued": 1800, "pressure": 1800}


def replay(port, token, family, pressure, priority):
    length, count, stagger, resume_len, resume_out = family
    with ThreadPoolExecutor(6) as pool:
        active = [Event(), Event()]
        jobs = {
            f"running{i}": pool.submit(generate, port, token+i, length, count+i*stagger, 0, event)
            for i, event in enumerate(active)
        }
        if not all(e.wait(timeout=10) for e in active):
            raise RuntimeError("initial decode barrier timed out")
        admitted = Event()
        jobs["queued"] = pool.submit(generate, port, token+2, length, count, 0, admitted)
        time.sleep(.025)
        jobs["target"] = pool.submit(generate, port, token+3, 128, 1, 10)
        jobs["target"].result()
        if not admitted.wait(timeout=10):
            raise RuntimeError("resume anchor not reached")
        if pressure:
            jobs["pressure"] = pool.submit(generate, port, token+5, length, count, 0)
        time.sleep(WAIT_S)
        jobs["resume"] = pool.submit(generate, port, token+4, resume_len, resume_out, priority)
        return {role: future.result() for role, future in jobs.items()}


def metrics(roles):
    resume = roles["resume"]
    due = resume["submitted_ns"]
    active = all(roles[r]["first_ns"] < due < roles[r]["last_ns"] for r in ("running1", "queued"))
    contender = roles.get("pressure")
    waiting = contender is None or contender["submitted_ns"] < due < contender["first_ns"]
    start = min(r["submitted_ns"] for r in roles.values())
    end = max(r["completed_ns"] for r in roles.values())
    checks = {"batch": (end-start)/1e6, "queued": roles["queued"]["ttft_ms"]}
    if contender is not None:
        checks["pressure"] = contender["ttft_ms"]
    return {
        "valid": active and waiting and roles["target"]["completed_ns"] < due
        and roles["target"]["first_ns"] < roles["queued"]["first_ns"],
        "resume_before_contender": None if contender is None else resume["first_ns"] < contender["first_ns"],
        "resume_ttft_ms": resume["ttft_ms"],
        "resume_decode_ms": resume["decode_ms"],
        "path_ms": (resume["completed_ns"] - roles["target"]["submitted_ns"])/1e6,
        "target_ttft_ms": roles["target"]["ttft_ms"],
        "violations": [role for role, value in checks.items() if value > SLO_MS[role]],
        **{f"{k}_ms": v for k, v in checks.items()},
    }


def compare(zero, high):
    if zero.keys() != high.keys():
        raise ValueError("unmatched request roles")
    a, b = metrics(zero), metrics(high)
    return {"zero": a, "high": b, "mismatches": sorted(
        role for role in zero if zero[role]["output_digest"] != high[role]["output_digest"]),
        "flipped": a["resume_before_contender"] is False and b["resume_before_contender"] is True,
        **{f"{key}_saved": a[key] - b[key] for key in
           ("target_ttft_ms", "resume_ttft_ms", "resume_decode_ms", "path_ms", "batch_ms")},
    }


def collect(port, out):
    rows = []
    for i, family in enumerate(FAMILIES):
        for repeat in range(3):
            cells = [(False, 0), (True, 10), (True, 0), (False, 10)]
            if (i + repeat) % 2:
                cells.reverse()
            token = 31000 + i*128 + repeat*8
            arms = {f"{int(q)}/{p}": replay(port, token, family, q, p) for q, p in cells}
            rows.append({"family": i, "trial": repeat, "order": cells, "arms": arms,
                         "comparisons": {str(q): compare(arms[f"{q}/0"], arms[f"{q}/10"]) for q in (0, 1)}})
            dump(out / "pairs.json", rows)
    return rows


def summarize(rows):
    result = {}
    for pressure in ("0", "1"):
        pairs = [row["comparisons"][pressure] for row in rows]
        result[pressure] = {
            "pairs": len(pairs),
            "valid_pairs": sum(r["zero"]["valid"] and r["high"]["valid"] for r in pairs),
            "order_flips": sum(r["flipped"] for r in pairs),
            "token_mismatches": sum(len(r["mismatches"]) for r in pairs),
            "slo_violations": {arm: sum(bool(r[arm]["violations"]) for r in pairs)
                               for arm in ("zero", "high")},
            "median_savings": {key: median(r[key] for r in pairs) for key in pairs[0] if key.endswith("_saved")},
            "contender_ttft_penalty_ms": median(r["high"]["pressure_ms"]-r["zero"]["pressure_ms"]
                                                for r in pairs) if pressure == "1" else None,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18797)
    parser.add_argument("--ready-timeout", type=float, default=120)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True)
    dump(args.out_dir / "protocol.json", {"families": FAMILIES, "repeats": 3, "slo_ms": SLO_MS,
         "wait_s": WAIT_S, "first_stage_priority": 10, "resume_priority": [0, 10],
         "pressure_control": [False, True], "preemption": False,
         "primary": "resume TTFT within pressure stratum, with no-contender negative control"})
    print("Paired resume priority with/without a queued contender; first-stage action is fixed.", flush=True)
    rows = run(args, args.out_dir / "engine", dtype="bfloat16",
               extra_args=MODES["deterministic_triton_bf16"], priority_collect=collect)
    summary = summarize(rows)
    dump(args.out_dir / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
