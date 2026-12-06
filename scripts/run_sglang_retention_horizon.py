#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""One eviction-priority decision across successive KV-pressure windows."""

import argparse
from pathlib import Path
from statistics import mean
from time import monotonic_ns
from urllib.request import urlopen

from run_sglang_retention_externality import (
    FLOOR_MS, JITTER_MS, MIN_READBACK_BYTES, MS, ORDERS, PROCESSES, RESUME_SLO_MS,
    SLOTS, TAIL_MARGIN_MS, allocation, cache_hit, dump, elapsed, launch,
    profile_coverage, request_at, run, select,
)

LENGTHS = (1920, 1952)
CYCLES, BLOCKS, TICK_MS = 4, 2, 165
PHASES = ("pressure_a", "pressure_b", "peer", "target")


def schedule(length, root):
    yield "prime", root, length
    for cycle in range(CYCLES):
        a, b = (1632 - 64 * cycle, 1600 - 64 * cycle)
        yield f"{cycle}/pressure_a", root + 1 + 2 * cycle, a
        yield f"{cycle}/pressure_b", root + 2 + 2 * cycle, b
        yield f"{cycle}/peer", root + 2 + 2 * cycle, b
        yield f"{cycle}/target", root, length


def replay(port, selector, length, arm, root):
    with urlopen(f"http://127.0.0.1:{port}/flush_cache", timeout=10) as response:
        response.read()
    fee = select(selector, root if arm == "gpu" else -1)
    anchor = monotonic_ns()
    steps = {}
    for i, (phase, token, n) in enumerate(schedule(length, root)):
        due = anchor + i * TICK_MS * MS
        steps[phase] = request_at(port, token, n, due) | {"due_ns": due, "token": token, "length": n}
    return dict(arm=arm, steps=steps, fee_ms=fee if arm == "gpu" else 0)


def collect(port, out, process, selector, *, profile=False):
    rows, windows = {}, {}
    for length in LENGTHS[:: -1 if process % 2 else 1]:
        for block in range(1 if profile else BLOCKS):
            order = ORDERS[(process + block) % 2]
            for i, arm in enumerate(order[:2] if profile else order):
                key = f"{length}/{block}/{i}"
                row = replay(port, selector, length, arm, 60700 + 100 * process + 20 * block)
                rows[key] = row
                if profile:
                    windows.update({f"{key}/{p}": r for p, r in row["steps"].items() if p != "prime"})
                dump(out / "workflows.json", rows)
    if profile:
        dump(out / "requests.json", windows)
    return (rows, windows) if profile else rows


def witness(rows, copies, coverage):
    expected = {f"{key}/{phase}": (phase.endswith("/target") and row["arm"] == "host", phase, r)
                for key, row in rows.items() for phase, r in row["steps"].items() if phase != "prime"}
    return (bool(expected) and expected.keys() == copies.keys() == coverage.keys()
            and all(coverage[k] > 0 and (copies[k]["bytes"] >= MIN_READBACK_BYTES) == read
                    and (not p.endswith(("/peer", "/target")) or cache_hit(r, r["length"]))
                    for k, (read, p, r) in expected.items()))


def audit(rows, order):
    if tuple(r["arm"] for r in rows) != order:
        raise ValueError("unexpected replay order")
    signatures, valid = set(), True
    for row in rows:
        steps = row["steps"]
        expected = tuple(p for p, _, _ in schedule(1, 0))
        if tuple(steps) != expected:
            raise ValueError("incomplete trace")
        rs = list(steps.values())
        signatures.add(tuple((r["token"], r["length"], r["output_digest"]) for r in rs))
        valid &= (all(abs(r["submitted_ns"] - r["due_ns"]) <= JITTER_MS * MS for r in rs)
            and all(a["completed_ns"] <= b["due_ns"] for a, b in zip(rs, rs[1:]))
            and all(0 <= elapsed(row, p, "first_ns") <= RESUME_SLO_MS for p in expected[1:])
            and all(cache_hit(r, r["length"]) for p, r in steps.items()
                    if p.endswith(("/peer", "/target"))))

    def cost(row, cycles):
        return sum(elapsed(row, f"{i}/{p}") for i in range(cycles) for p in PHASES)

    arms = {arm: [r for r in rows if r["arm"] == arm] for arm in ("host", "gpu")}
    pairs = [(a, b) if a["arm"] == "host" else (b, a) for a, b in (rows[:2], rows[2:])]
    return dict(valid=valid and len(signatures) == 1,
        net_ms={n: [cost(h, n) - cost(g, n) - g["fee_ms"] for h, g in pairs]
                for n in (1, CYCLES)},
        null_ms={n: [abs(cost(a, n) - cost(b, n)) for a, b in arms.values()] for n in (1, CYCLES)},
        fee_ms=[g["fee_ms"] for _, g in pairs],
        target_gain_ms=[sum(elapsed(h, f"{i}/target") - elapsed(g, f"{i}/target")
                            for i in range(CYCLES)) for h, g in pairs],
        tail={p: {arm: max(elapsed(r, f"{i}/{p}", "first_ns")
                           for r in group for i in range(CYCLES))
                  for arm, group in arms.items()} for p in PHASES[:-1]})


def assess(stages):
    if len(stages) != PROCESSES:
        raise ValueError("incomplete processes")
    result = {}
    for length in LENGTHS:
        cells = []
        for process, rows in enumerate(stages):
            blocks = [audit([rows[f"{length}/{b}/{i}"] for i in range(4)], ORDERS[(process+b) % 2])
                      for b in range(BLOCKS)]
            tails = {p: {a: max(b["tail"][p][a] for b in blocks) for a in ("host", "gpu")}
                     for p in PHASES[:-1]}
            cells.append(dict(valid=all(b["valid"] for b in blocks), blocks=blocks, tails=tails,
                fee_ms=mean(v for b in blocks for v in b["fee_ms"]),
                target_gain_ms=mean(v for b in blocks for v in b["target_gain_ms"]),
                **{k: {n: mean(v for b in blocks for v in b[k][n]) for n in (1, CYCLES)}
                   for k in ("net_ms", "null_ms")}))
        floors = {n: max(FLOOR_MS, *(p["null_ms"][n] for p in cells)) for n in (1, CYCLES)}
        result[length] = dict(processes=cells, floors=floors,
            passed=all(p["valid"] and p["net_ms"][CYCLES] > floors[CYCLES]
                and p["target_gain_ms"] > FLOOR_MS
                and all(t["gpu"] - t["host"] <= TAIL_MARGIN_MS for t in p["tails"].values())
                for p in cells))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--port", type=int, default=18911)
    args = p.parse_args()
    args.model = args.model.resolve(strict=True)
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True)
    args.ready_timeout, args.profile_seconds = 30, 39
    dump(args.out_dir / "protocol.json", dict(model=str(args.model), lengths=LENGTHS, slots=SLOTS,
        schedules={n: list(schedule(n, 0)) for n in LENGTHS}, cycles=CYCLES, tick_ms=TICK_MS,
        blocks=BLOCKS, processes=PROCESSES, orders=ORDERS, floor_ms=FLOOR_MS,
        tail_margin_ms=TAIL_MARGIN_MS, slo_ms=RESUME_SLO_MS, jitter_ms=JITTER_MS,
        min_readback_bytes=MIN_READBACK_BYTES,
        gate="each process: target saving > 5 ms; billed sum of all scored response-time savings "
             "> max(5 ms, highest process mean of absolute same-arm differences); "
             "each background role's sample max TTFT <= baseline max + 5 ms",
        accounting="one selector update; no inter-cycle flush; first cycle reported as nested contrast"))
    selector = args.out_dir / "selector"
    select(selector, -1)

    def stage(name, process, profile):
        path = args.out_dir / name
        return run(args, path, SLOTS, dtype="bfloat16", launch=launch(selector), profile_kv=profile,
            extra_args=("--attention-backend", "flashinfer"),
            kv_collect=lambda port, dst: collect(port, dst, process, selector, profile=profile))

    print("Verify four target readbacks versus none, with no peer readbacks", flush=True)
    (rows, windows), copies = stage("profile", PROCESSES, True)
    coverage = profile_coverage(args.out_dir / "profile/cuda.sqlite", windows)
    verified = witness(rows, copies, coverage)
    dump(args.out_dir / "mechanism.json", dict(verified=verified, copies=copies, coverage=coverage))
    if not verified:
        print("Readback signature did not replicate; no scoring", flush=True)
        return
    stages, pools = [], []
    for process in range(PROCESSES):
        print(f"Unprofiled retention horizon: process {process + 1}/{PROCESSES}", flush=True)
        stages.append(stage(f"plain-{process}", process, False)[0])
        pools.append(allocation(args.out_dir / f"plain-{process}/server.log"))
    dump(args.out_dir / "summary.json", dict(families=assess(stages), gpu_pools=pools))


if __name__ == "__main__":
    main()
