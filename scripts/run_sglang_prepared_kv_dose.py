#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Measure the continuation cost of two independently prepared KV readbacks."""

import argparse
from pathlib import Path
import re
from statistics import mean
from time import monotonic_ns
from urllib.request import urlopen

from run_sglang_cutover_cost import RESUME_SLO_MS, WORKFLOW_SLO_MS, dump, server
from run_sglang_prepared_residency import FLOOR_MS, JITTER_MS, SLOTS, cache_hit
from run_sglang_pressure_frontier import request_at
from run_sglang_priority_kv_mechanisms import generate, profile_coverage, run

LENGTHS = (1632, 1888)
PREP = {0: (2, 3, 0, 1), 1: (1, 2, 3, 0), 2: (0, 1, 2, 3), 3: (0, 1, 2, 3)}
TICKS = (0, 165, 330, 495)
PREFETCH_MS, RELEASE_MS = 660, 820
PROCESSES, BLOCKS = 3, 2
MILLI = 1_000_000


def order(process, block):
    cycle = (0, 1, 3, 2)
    offset = (process + 2 * block) % len(cycle)
    forward = cycle[offset:] + cycle[:offset]
    return forward + forward[::-1]


def continuation(port, length, root, due):
    first = request_at(port, root, length, due) | {"due_ns": due, "token": root}
    second = generate(port, root + 1, length) | {
        "due_ns": first["completed_ns"], "token": root + 1}
    return [first, second]


def replay(port, length, arm, root):
    reset = monotonic_ns()
    with urlopen(f"http://127.0.0.1:{port}/flush_cache", timeout=10) as response:
        response.read()
    anchor = monotonic_ns()
    prep = []
    for tick, role in zip(TICKS, PREP[arm], strict=True):
        due = anchor + tick * MILLI
        prep.append(request_at(port, root + role, length, due) | {"due_ns": due})
    prefetch_due, release = (anchor + offset * MILLI for offset in (PREFETCH_MS, RELEASE_MS))
    extra = continuation(port, length, root, prefetch_due) if arm == 3 else []
    score = continuation(port, length, root, release)
    return dict(arm=arm, prep=prep, extra=extra, score=score, flush_ms=(anchor-reset)/MILLI,
                prep_active_ms=sum(r["completed_ns"]-r["submitted_ns"] for r in prep)/MILLI,
                extra_ms=(extra[-1]["completed_ns"]-prefetch_due)/MILLI if extra else 0,
                score_ms=(score[-1]["completed_ns"]-release)/MILLI)


def collect(port, out, process, *, profile=False):
    rows, windows = {}, {}
    for length in LENGTHS[::(-1 if process % 2 else 1)]:
        for block in range(1 if profile else BLOCKS):
            sequence = order(process, block)
            for i, arm in enumerate(sequence[:4] if profile else sequence):
                key = f"{length}/{block}/{i}"
                root = 53800 + 128 * process + 16 * block + 4 * LENGTHS.index(length)
                row = replay(port, length, arm, root)
                rows[key] = row
                for name in ("extra", "score"):
                    windows.update({f"{key}/{name}/{j}": r for j, r in enumerate(row[name])})
                dump(out / "workflows.json", rows)
    if profile:
        dump(out / "requests.json", windows)
    return (rows, windows) if profile else rows


def check_profile(rows, copies, coverage):
    expected = {
        f"{key}/{phase}/{i}": (int(key.split("/")[0]), r,
            phase == "extra" or row["arm"] == 2 or (row["arm"] == 1 and i == 1))
        for key, row in rows.items() for phase in ("extra", "score")
        for i, r in enumerate(row[phase])
    }
    return (bool(expected) and copies.keys() == coverage.keys() == expected.keys()
            and all(coverage[k] > 0 and cache_hit(r, length)
                    and (copies[k]["bytes"] > 0) == read
                    for k, (length, r, read) in expected.items()))


def audit_block(rows, length, sequence):
    if tuple(r["arm"] for r in rows) != sequence:
        raise ValueError("missing or out-of-order arm")
    halves = [{r["arm"]: r for r in part} for part in (rows[:4], rows[4:])]
    timings = [r for row in rows for r in (*row["prep"], *row["extra"], *row["score"])]
    jitter = max(abs(r["submitted_ns"] - r["due_ns"]) / MILLI for r in timings)
    same_work = len({tuple((r["token"], r["output_digest"]) for r in row["score"])
                     for row in rows}) == 1
    valid = jitter <= JITTER_MS and same_work and all(
        len(row["score"]) == 2 and len(row["extra"]) == (2 if row["arm"] == 3 else 0)
        and len(row["prep"]) == len(TICKS)
        and row["prep"][-1]["completed_ns"] <= (
            row["extra"][0] if row["extra"] else row["score"][0])["due_ns"]
        and (not row["extra"] or row["extra"][-1]["completed_ns"] <= row["score"][0]["due_ns"])
        and 0 <= row["score_ms"] <= WORKFLOW_SLO_MS
        and all(cache_hit(r, length) and 0 <= r["first_ns"]-r["due_ns"] <= RESUME_SLO_MS*MILLI
                for r in row["score"])
        and (not row["extra"] or [r["output_digest"] for r in row["extra"]]
             == [r["output_digest"] for r in row["score"]])
        for row in rows)
    a, b = halves
    return dict(valid=valid, jitter_ms=jitter,
                null_ms=[abs(a[d]["score_ms"]-b[d]["score_ms"]) for d in PREP],
                gains_ms={f"{x}-{y}": [h[x]["score_ms"]-h[y]["score_ms"] for h in halves]
                          for x, y in ((1, 0), (2, 1), (2, 0), (2, 3))},
                prefetch_cost_ms=[h[3]["extra_ms"] for h in halves],
                prefetch_charged_ms=[h[2]["score_ms"]-h[3]["score_ms"]-h[3]["extra_ms"]
                                     for h in halves])


def assess(stages):
    if len(stages) != PROCESSES:
        raise ValueError("incomplete process set")
    output = {}
    for length in LENGTHS:
        blocks = []
        for process, stage in enumerate(stages):
            audit = [audit_block([stage[f"{length}/{block}/{i}"] for i in range(8)],
                                 length, order(process, block)) for block in range(BLOCKS)]
            blocks.append(dict(process=process, valid=all(b["valid"] for b in audit),
                null_ms=mean(v for b in audit for v in b["null_ms"]),
                gains_ms={k: mean(v for b in audit for v in b["gains_ms"][k])
                          for k in audit[0]["gains_ms"]},
                prefetch_cost_ms=mean(v for b in audit for v in b["prefetch_cost_ms"]),
                prefetch_charged_ms=mean(v for b in audit for v in b["prefetch_charged_ms"]),
                blocks=audit))
        floor = max(FLOOR_MS, *(b["null_ms"] for b in blocks))
        output[length] = dict(floor_ms=floor, processes=blocks,
            total_pass=all(b["valid"] and b["gains_ms"]["2-0"] > floor for b in blocks),
            dose_pass=all(b["valid"] and all(b["gains_ms"][k] > floor for k in ("1-0", "2-1"))
                          for b in blocks))
    return output


def allocation(log):
    m = re.search(r"KV Cache is allocated\. #tokens: (\d+), K size: ([\d.]+) GB, V size: ([\d.]+) GB",
                  log.read_text(errors="replace"))
    if m is None or int(m[1]) != SLOTS:
        raise ValueError(f"missing expected pool allocation in {log}")
    return dict(slots=int(m[1]), k_reported_gb=float(m[2]), v_reported_gb=float(m[3]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--port", type=int, default=18908)
    args = p.parse_args()
    args.model = args.model.resolve(strict=True)
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True)
    args.ready_timeout, args.profile_seconds = 28, 34
    dump(args.out_dir / "protocol.json", dict(model=str(args.model), lengths=LENGTHS, slots=SLOTS,
         prep=PREP, prep_ticks_ms=TICKS, prefetch_ms=PREFETCH_MS, release_ms=RELEASE_MS,
         resume_slo_ms=RESUME_SLO_MS, workflow_slo_ms=WORKFLOW_SLO_MS, jitter_ms=JITTER_MS,
         practical_floor_ms=FLOOR_MS, orders=[[order(p, b) for b in range(BLOCKS)]
         for p in range(PROCESSES)], arm3="arm 2 followed by real prefetch before common release",
         estimator="all process means > max(practical floor, largest process absolute-null mean)",
         perf_bill="foreground saving minus full measured prefetch wall; fixed idle lead excluded"))
    path = args.out_dir / "profile"
    print("Witness 0/1/2 readbacks and audit proactive warm-up separately", flush=True)
    (rows, windows), copies = run(args, path, SLOTS, dtype="bfloat16",
        extra_args=("--attention-backend", "flashinfer"),
        kv_collect=lambda port, dst: collect(port, dst, PROCESSES, profile=True))
    coverage = profile_coverage(path / "cuda.sqlite", windows)
    verified = check_profile(rows, copies, coverage)
    dump(args.out_dir / "mechanism.json", dict(verified=verified, coverage=coverage, copies=copies,
         gpu_pool=allocation(path / "server.log")))
    if not verified:
        print("Readback dose not witnessed; timing comparison withheld", flush=True)
        return
    stages, pools = [], []
    for process in range(PROCESSES):
        path = args.out_dir / f"plain-{process}"
        print(f"Measure counterbalanced unprofiled process {process}", flush=True)
        with server(args, path, SLOTS):
            generate(args.port, 16000, 128, 8)
            stages.append(collect(args.port, path, process))
        pools.append(allocation(path / "server.log"))
    dump(args.out_dir / "summary.json", dict(families=assess(stages), gpu_pools=pools))


if __name__ == "__main__":
    main()
