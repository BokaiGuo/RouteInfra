#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Measure identical continuation paths after independently witnessed KV preparation."""

import argparse
from pathlib import Path
from statistics import mean
from time import monotonic_ns
from urllib.request import urlopen

from run_sglang_cutover_cost import RESUME_SLO_MS, WORKFLOW_SLO_MS, dump, server
from run_sglang_pressure_frontier import request_at
from run_sglang_priority_kv_mechanisms import generate, profile_coverage, run
from run_sglang_residency_pair import FLOOR_MS, JITTER_MS, ORDERS, SLOTS, TICKS_MS, cache_hit

LENGTHS = (1616, 1840)
PROCESSES, QUARTETS = 3, 2
PREP = {"host": (0, 1, 2), "gpu": (1, 2, 0)}


def replay(port, length, state, root):
    started = monotonic_ns()
    with urlopen(f"http://127.0.0.1:{port}/flush_cache", timeout=10) as response:
        response.read()
    anchor = monotonic_ns()
    prep = []
    for tick, role in zip(TICKS_MS[:3], PREP[state], strict=True):
        due = anchor + tick * 1_000_000
        prep.append(request_at(port, root + role, length, due) | {"due_ns": due, "role": role})
    due = anchor + TICKS_MS[-1] * 1_000_000
    resume = request_at(port, root, length, due) | {"due_ns": due, "token": root}
    # The same dependent hot follow-up is released upon resume completion in both arms.
    follow = generate(port, root, length) | {"due_ns": resume["completed_ns"], "token": root}
    return dict(state=state, prep=prep, score=[resume, follow],
                prep_wall_ms=(due - started) / 1e6,
                flush_ms=(anchor - started) / 1e6,
                prep_active_ms=sum(r["completed_ns"] - r["submitted_ns"] for r in prep) / 1e6,
                score_ms=(follow["completed_ns"] - due) / 1e6)


def collect(port, out, process, *, profile=False):
    rows, windows = {}, {}
    for length in LENGTHS[::(-1 if process % 2 else 1)]:
        for block in range(1 if profile else QUARTETS):
            order = ORDERS[(process + block) % 2]
            for i, state in enumerate(order):
                key = f"{length}/{block}/{i}"
                root = 54800 + 128 * process + 16 * block + 4 * LENGTHS.index(length)
                row = replay(port, length, state, root)
                rows[key] = row
                windows.update({f"{key}/{j}": r for j, r in enumerate(row["score"])})
                dump(out / "workflows.json", rows)
    if profile:
        dump(out / "requests.json", windows)
    return (rows, windows) if profile else rows


def check_profile(rows, copies, coverage):
    expected = {f"{key}/{i}": (int(key.split("/")[0]), row["state"], i, r)
                for key, row in rows.items() for i, r in enumerate(row["score"])}
    return (bool(expected) and copies.keys() == coverage.keys() == expected.keys()
            and all(coverage[k] > 0 and cache_hit(r, length)
                    and (copies[k]["bytes"] > 0) == (state == "host" and i == 0)
                    for k, (length, state, i, r) in expected.items()))


def audit_quartet(rows, length, order):
    if tuple(r["state"] for r in rows) != order or any(len(r["score"]) != 2 for r in rows):
        raise ValueError("incomplete or out-of-order quartet")
    arms = {state: [r for r in rows if r["state"] == state] for state in PREP}
    pairs = [(a, b) if a["state"] == "host" else (b, a)
             for a, b in (rows[:2], rows[2:])]

    def phase_ms(row, index, field="completed_ns"):
        step = row["score"][index]
        return (step[field] - step["due_ns"]) / 1e6

    initial = [r["score"][0] for r in rows]
    return dict(
        gains_ms=[h["score_ms"] - g["score_ms"] for h, g in pairs],
        first_token_gains_ms=[phase_ms(h, 0, "first_ns") - phase_ms(g, 0, "first_ns")
                              for h, g in pairs],
        followup_gains_ms=[phase_ms(h, 1) - phase_ms(g, 1) for h, g in pairs],
        null_ms={state: abs(a["score_ms"] - b["score_ms"]) for state, (a, b) in arms.items()},
        costs_ms={key: {state: mean(r[key] for r in arm) for state, arm in arms.items()}
                  for key in ("prep_wall_ms", "prep_active_ms", "flush_ms")},
        max_arrival_jitter_ms=max(abs(r["submitted_ns"] - r["due_ns"]) / 1e6
                                  for row in rows for r in [*row["prep"], *row["score"]]),
        prep_completed_before_score=all(row["prep"][-1]["completed_ns"] <= r["due_ns"]
                                        for row, r in zip(rows, initial, strict=True)),
        parity=len({tuple(r["output_digest"] for r in row["score"]) for row in rows}) == 1,
        identical_requests=len({tuple(r["token"] for r in row["score"]) for row in rows}) == 1,
        hits=all(cache_hit(r, length) for row in rows for r in row["score"]),
        slo=all(0 <= row["score_ms"] <= WORKFLOW_SLO_MS
                and 0 <= phase_ms(row, 0, "first_ns") <= RESUME_SLO_MS for row in rows),
    )


def assess(stages):
    if len(stages) != PROCESSES:
        raise ValueError("missing independent process")
    result = {}
    for length in LENGTHS:
        blocks = []
        for process, rows in enumerate(stages):
            quartets = [audit_quartet([rows[f"{length}/{block}/{i}"] for i in range(4)],
                                      length, ORDERS[(process + block) % 2])
                        for block in range(QUARTETS)]
            blocks.append(dict(process=process, quartets=quartets,
                effect_ms=mean(v for q in quartets for v in q["gains_ms"]),
                same_state_noise_ms=mean(v for q in quartets for v in q["null_ms"].values()),
                valid=all(q["parity"] and q["identical_requests"] and q["hits"] and q["slo"]
                          and q["prep_completed_before_score"]
                          and q["max_arrival_jitter_ms"] <= JITTER_MS for q in quartets)))
        floor = max(FLOOR_MS, *(b["same_state_noise_ms"] for b in blocks))
        result[length] = dict(processes=blocks, floor_ms=floor,
                              passed=all(b["valid"] and b["effect_ms"] > floor for b in blocks))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--port", type=int, default=18907)
    args = p.parse_args()
    args.model = args.model.resolve(strict=True)
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True)
    args.ready_timeout, args.profile_seconds = 28, 32
    dump(args.out_dir / "protocol.json", dict(model=str(args.model), lengths=LENGTHS, slots=SLOTS,
        orders=ORDERS, prep=PREP, ticks_ms=TICKS_MS, independent_processes=PROCESSES, quartets=QUARTETS,
        resume_slo_ms=RESUME_SLO_MS, score_slo_ms=WORKFLOW_SLO_MS, jitter_ms=JITTER_MS,
        floor_ms=FLOOR_MS, release="fixed first release; identical dependent follow-up after completion",
        estimator="each process mean host minus GPU exceeds max(5 ms, largest per-process mean absolute null)",
        accounting="flush, preparation service and scheduled setup recorded separately from scored continuation"))
    path = args.out_dir / "profile"
    print("Witness host restore at fixed release; verify zero qualifying H2D for hot follow-up", flush=True)
    (rows, windows), copies = run(args, path, SLOTS, dtype="bfloat16",
        extra_args=("--attention-backend", "flashinfer"),
        kv_collect=lambda port, dst: collect(port, dst, 3, profile=True))
    coverage = profile_coverage(path / "cuda.sqlite", windows)
    verified = check_profile(rows, copies, coverage)
    dump(args.out_dir / "mechanism.json", dict(verified=verified, coverage=coverage, copies=copies))
    if not verified:
        print("Residency contrast failed profiler gate; no scoring", flush=True)
        return
    stages = []
    for process in range(PROCESSES):
        print(f"Unprofiled counterbalanced replay: process {process}", flush=True)
        path = args.out_dir / f"plain-{process}"
        with server(args, path, SLOTS):
            generate(args.port, 16000, 128, 8)
            stages.append(collect(args.port, path, process))
    dump(args.out_dir / "summary.json", assess(stages))


if __name__ == "__main__":
    main()
