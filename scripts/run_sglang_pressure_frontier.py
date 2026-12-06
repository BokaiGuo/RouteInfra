#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Move only the second pressure request across a fixed resume boundary."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
import time
from urllib.request import urlopen

from run_sglang_cutover_cost import dump, generate, server
from run_sglang_priority_kv_mechanisms import profile_coverage, run

OFFSETS = (-150, -40, 40)
LENGTHS = (1552, 1792)
ROUNDS = 3
DEADLINE_MS = 300


def request_at(port, token, length, due):
    time.sleep(max(0, due - time.monotonic_ns()) / 1e9)
    return generate(port, token, length)


def replay(port, length, offset, *, trial, round_count=ROUNDS):
    with urlopen(f"http://127.0.0.1:{port}/flush_cache", timeout=10) as response:
        response.read()
    start = time.monotonic_ns()
    rounds = []
    with ThreadPoolExecutor(1) as worker:
        for i in range(round_count):
            token = 59000 + 64 * trial + 4 * i
            prime = generate(port, token, length)
            due = prime["completed_ns"] + DEADLINE_MS * 1_000_000
            first = generate(port, token + 1, length)
            pressure_due = due + offset * 1_000_000
            if first["completed_ns"] > pressure_due:
                raise RuntimeError("first pressure request overran the second request's schedule")
            job = worker.submit(request_at, port, token + 2, length, pressure_due)
            resume = request_at(port, token, length, due)
            pressure = job.result()
            rounds.append(dict(due_ns=due, prime=prime, first=first, pressure=pressure, resume=resume))
    last = max(rounds[-1][k]["completed_ns"] for k in ("pressure", "resume"))
    return dict(rounds=rounds, start_ns=start, workflow_ms=(last - start) / 1e6)


def collect(port, out, *, block, profile=False):
    rows, windows = {}, {}
    for trial in range(1 if profile else 2):
        for length in LENGTHS[::(-1 if (block + trial) % 2 else 1)]:
            for offset in OFFSETS[::(-1 if (block + trial) % 2 else 1)]:
                key = f"{length}/{trial}/{offset}"
                rows[key] = replay(port, length, offset, trial=trial)
                windows.update({f"{key}/{i}": r["resume"] for i, r in enumerate(rows[key]["rounds"])})
                dump(out / "workflows.json", rows)
    if profile:
        dump(out / "requests.json", windows)
    return windows if profile else rows


def landmarks(row):
    due = row["due_ns"]
    parts = {f"{role}_{field}_ms": (row[role][field] - due) / 1e6
             for role in ("pressure", "resume")
             for field in ("submitted_ns", "first_ns", "completed_ns")}
    return parts


def audit(rows):
    result = []
    for length in LENGTHS:
        for trial in range(2):
            parent = rows[f"{length}/{trial}/{OFFSETS[0]}"]
            for offset in OFFSETS:
                candidate = rows[f"{length}/{trial}/{offset}"]
                paired = list(zip(parent["rounds"], candidate["rounds"], strict=True))
                phase = [landmarks(b) for _, b in paired]
                result.append(dict(length=length, trial=trial, offset_ms=offset,
                    parity=all(a[k]["output_digest"] == b[k]["output_digest"]
                               for a, b in paired for k in ("prime", "first", "pressure", "resume")),
                    overlap_at_resume=sum(b["pressure"]["submitted_ns"] < b["resume"]["submitted_ns"]
                                          < b["pressure"]["completed_ns"] for _, b in paired),
                    landmarks_ms=phase, resume_delta_ms=median(
                        (b["resume"]["first_ns"] - b["due_ns"])
                        - (a["resume"]["first_ns"] - a["due_ns"]) for a, b in paired) / 1e6,
                    workflow_delta_ms=candidate["workflow_ms"] - parent["workflow_ms"]))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--port", type=int, default=18897)
    args = p.parse_args()
    args.model = args.model.resolve(strict=True)
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True)
    args.ready_timeout, args.profile_seconds = 42, 40
    dump(args.out_dir / "protocol.json", dict(offsets_ms=OFFSETS, lengths=LENGTHS,
         rounds=ROUNDS, deadline_ms=DEADLINE_MS, capacity=8192, processes=2, trials=2))
    path = args.out_dir / "profile"
    windows, copies = run(args, path, 8192, dtype="bfloat16",
        extra_args=("--attention-backend", "flashinfer"),
        kv_collect=lambda port, out: collect(port, out, block=0, profile=True))
    coverage = profile_coverage(path / "cuda.sqlite", windows)
    verified = set(copies) == set(windows) and all(c["bytes"] == 0 for c in copies.values())
    dump(args.out_dir / "mechanism.json", dict(verified=verified, coverage=coverage, copies=copies))
    if not verified:
        return
    results = []
    for block in range(2):
        path = args.out_dir / f"plain-{block}"
        with server(args, path, 8192):
            generate(args.port, 16000, 128, 8)
            results.append(audit(collect(args.port, path, block=block)))
    dump(args.out_dir / "summary.json", results)


if __name__ == "__main__":
    main()
