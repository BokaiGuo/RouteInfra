#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pair GPU-resident and host-restored resumes within the same engine."""

import argparse
from pathlib import Path
from statistics import median
import time
from urllib.request import urlopen

from run_sglang_cutover_cost import RESUME_SLO_MS, WORKFLOW_SLO_MS, dump, generate, server
from run_sglang_pressure_frontier import LENGTHS, request_at
from run_sglang_priority_kv_mechanisms import profile_coverage, run

SLOTS, ROUNDS = 4096, 3
TICKS_MS = (0, 140, 280, 450)
ORDERS = (("host", "gpu", "gpu", "host"), ("gpu", "host", "host", "gpu"))
ROLES = {"host": (0, 1, 2, 0), "gpu": (1, 2, 0, 0)}
FLOOR_MS = 5
JITTER_MS = 5


def replay(port, length, state, root):
    with urlopen(f"http://127.0.0.1:{port}/flush_cache", timeout=10) as response:
        response.read()
    start = time.monotonic_ns()
    rounds = []
    for i in range(ROUNDS):
        anchor = time.monotonic_ns()
        requests = []
        for tick, role in zip(TICKS_MS, ROLES[state], strict=True):
            due = anchor + tick * 1_000_000
            row = request_at(port, root + 4 * i + role, length, due)
            requests.append(row | {"due_ns": due, "role": role})
        rounds.append(requests)
    return {"rounds": rounds, "workflow_ms": (rounds[-1][-1]["completed_ns"] - start) / 1e6}


def collect(port, out, *, process, profile=False):
    rows, windows = {}, {}
    for length in LENGTHS[::(-1 if process % 2 else 1)]:
        for block in range(1 if profile else 2):
            order = ("host", "gpu") if profile else ORDERS[(process + block) % 2]
            for i, state in enumerate(order):
                key = f"{length}/{block}/{i}"
                row = replay(port, length, state, 59000 + 64 * block)
                rows[key] = row | {"state": state}
                windows.update({f"{key}/{j}": r[-1] for j, r in enumerate(row["rounds"])})
                dump(out / "workflows.json", rows)
    if profile:
        dump(out / "requests.json", windows)
    return (rows, windows) if profile else rows


def cache_hit(row, length):
    return row["cached_tokens"] >= length - 16


def check_profile(rows, copies):
    expected = {f"{key}/{i}": (row["state"], int(key.split("/")[0]), step[-1])
                for key, row in rows.items() for i, step in enumerate(row["rounds"])}
    return (bool(expected) and set(copies) == set(expected)
            and all(cache_hit(r, length)
                    and (copies[key]["bytes"] > 0) == (state == "host")
                    for key, (state, length, r) in expected.items()))


def signature(row):
    return tuple((tuple(sorted((r["role"], r["output_digest"]) for r in step[:-1])),
                  step[-1]["output_digest"]) for step in row["rounds"])


def assess(stages):
    result = {}
    for length in LENGTHS:
        blocks = []
        for process, stages_rows in enumerate(stages):
            for block in range(2):
                rows = [stages_rows[f"{length}/{block}/{i}"] for i in range(4)]
                order = ORDERS[(process + block) % 2]
                if tuple(row["state"] for row in rows) != order:
                    raise ValueError("unbalanced state order")
                if any(len(row["rounds"]) != ROUNDS for row in rows):
                    raise ValueError("incomplete workflow")
                arms = {state: [row for row in rows if row["state"] == state] for state in ROLES}
                null = {state: a["workflow_ms"] - b["workflow_ms"] for state, (a, b) in arms.items()}
                gains = [next(r["workflow_ms"] for r in pair if r["state"] == "host")
                         - next(r["workflow_ms"] for r in pair if r["state"] == "gpu")
                         for pair in (rows[:2], rows[2:])]
                resume = {state: median((step[-1]["first_ns"] - step[-1]["due_ns"]) / 1e6
                          for row in arm for step in row["rounds"]) for state, arm in arms.items()}
                max_jitter = max(abs(r["submitted_ns"] - r["due_ns"]) / 1e6
                                 for row in rows for step in row["rounds"] for r in step)
                blocks.append(dict(process=process, block=block, gains_ms=gains, null_ms=null,
                    median_resume_ms=resume, max_arrival_jitter_ms=max_jitter,
                    parity=len({signature(row) for row in rows}) == 1,
                    hits=all(cache_hit(s[-1], length) for r in rows for s in r["rounds"]),
                    slo=all(row["workflow_ms"] <= WORKFLOW_SLO_MS * ROUNDS
                            and all(0 <= s[-1]["first_ns"] - s[-1]["due_ns"] <= RESUME_SLO_MS * 1e6
                                    for s in row["rounds"]) for row in rows)))
        floor = max(FLOOR_MS, *(abs(n) for b in blocks for n in b["null_ms"].values()))
        result[length] = dict(blocks=blocks, floor_ms=floor,
            passed=all(b["parity"] and b["hits"] and b["slo"]
                       and b["max_arrival_jitter_ms"] <= JITTER_MS and min(b["gains_ms"]) > floor
                       for b in blocks))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--port", type=int, default=18906)
    args = p.parse_args()
    args.model = args.model.resolve(strict=True)
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True)
    args.ready_timeout, args.profile_seconds = 40, 28
    dump(args.out_dir / "protocol.json", dict(model=str(args.model), slots=SLOTS, rounds=ROUNDS,
         ticks_ms=TICKS_MS, orders=ORDERS, roles=ROLES, lengths=LENGTHS,
         min_floor_ms=FLOOR_MS, jitter_ms=JITTER_MS, independent_processes=2,
         notes="fixed slots and arrival offsets; setup role permutation changes residency"))
    path = args.out_dir / "profile"
    print("Witness GPU hit versus host readback before scoring", flush=True)
    (rows, windows), copies = run(args, path, SLOTS, dtype="bfloat16",
        extra_args=("--attention-backend", "flashinfer"),
        kv_collect=lambda port, dst: collect(port, dst, process=0, profile=True))
    coverage = profile_coverage(path / "cuda.sqlite", windows)
    verified = check_profile(rows, copies)
    dump(args.out_dir / "mechanism.json", dict(verified=verified, coverage=coverage, copies=copies))
    if not verified:
        return
    stages = []
    for process in range(2):
        out = args.out_dir / f"plain-{process}"
        print(f"Unprofiled paired replay: process {process}", flush=True)
        with server(args, out, SLOTS):
            generate(args.port, 16000, 128, 8)
            stages.append(collect(args.port, out, process=process))
    dump(args.out_dir / "summary.json", assess(stages))


if __name__ == "__main__":
    main()
