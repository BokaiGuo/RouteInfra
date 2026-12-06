#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Measure whether fixed-deadline KV readback costs compound along a workflow."""

import argparse
from pathlib import Path
from statistics import median

from run_sglang_cutover_cost import RESUME_SLO_MS, WORKFLOW_SLO_MS, dump, generate, server
from run_sglang_matched_action_screen import BACKGROUND_LIMIT_MS, MIN_GAIN_MS, POOLS, ROLES
from run_sglang_pressure_frontier import DEADLINE_MS, LENGTHS, replay
from run_sglang_priority_kv_mechanisms import profile_coverage, run

PREFIX, FULL = 3, 9
OFFSET = -150
TRIALS = 2
CROSS = ((0, 1), (3, 2))
NULL = ((0, 3), (1, 2))


def checkpoint_ms(row, count):
    last = row["rounds"][count - 1]
    return (max(last[k]["completed_ns"] for k in ("pressure", "resume")) - row["start_ns"]) / 1e6


def collect(port, out, *, period, profile=False):
    rows, windows = {}, {}
    for trial in range(1 if profile else TRIALS):
        for length in LENGTHS[::(-1 if (period + trial) % 2 else 1)]:
            key = f"{length}/{trial}"
            row = replay(port, length, OFFSET, trial=trial, round_count=FULL)
            rows[key] = row
            windows.update({f"{key}/{i}": step["resume"] for i, step in enumerate(row["rounds"])})
            dump(out / "workflows.json", rows)
    if profile:
        dump(out / "requests.json", windows)
    return windows if profile else rows


def assess(stages, profiles):
    result = {}
    for length in LENGTHS:
        cells = [[p[f"{length}/{t}"] for t in range(TRIALS)] for p in stages]
        if any(len(r["rounds"]) != FULL for period in cells for r in period):
            raise ValueError("incomplete workflow")

        def contrast(i, j, *, suffix=False):
            def elapsed(row):
                return checkpoint_ms(row, FULL) - (checkpoint_ms(row, PREFIX) if suffix else 0)
            return median(elapsed(a) - elapsed(b) for a, b in zip(cells[i], cells[j], strict=True))

        full = [contrast(i, j) for i, j in CROSS]
        suffix = [contrast(i, j, suffix=True) for i, j in CROSS]
        prefix = [median(checkpoint_ms(a, PREFIX) - checkpoint_ms(b, PREFIX)
                         for a, b in zip(cells[i], cells[j], strict=True)) for i, j in CROSS]
        null = [contrast(i, j) for i, j in NULL]
        suffix_null = [contrast(i, j, suffix=True) for i, j in NULL]
        floor, suffix_floor = [max(MIN_GAIN_MS, *map(abs, values)) for values in (null, suffix_null)]
        counts = {
            pool: sum(profiles[pool][f"{length}/0/{i}"]["bytes"] > 0 for i in range(FULL))
            for pool in set(POOLS)
        }
        parity = all(len({tuple(step[k]["output_digest"] for step in period[t]["rounds"] for k in ROLES)
                          for period in cells}) == 1 for t in range(TRIALS))
        slo = all(checkpoint_ms(row, FULL) <= FULL * WORKFLOW_SLO_MS
                  and all(0 <= s["resume"]["first_ns"] - s["due_ns"] <= RESUME_SLO_MS * 1e6
                          for s in row["rounds"])
                  for period in cells for row in period)
        clean = all(step["pressure"]["completed_ns"] <= step["resume"]["submitted_ns"]
                    for period in cells for r in period for step in r["rounds"])
        penalty = max(b[k]["ttft_ms"] - a[k]["ttft_ms"] for i, j in CROSS
                      for x, y in zip(cells[i], cells[j], strict=True)
                      for a, b in zip(x["rounds"], y["rounds"], strict=True)
                      for k in ("first", "pressure"))
        result[length] = dict(profiled_readbacks=counts, parity=parity, slo=slo, no_overlap=clean,
            max_background_ttft_penalty_ms=penalty, prefix_gains_ms=prefix, full_gains_ms=full,
            extra_round_gains_ms=suffix, full_null_ms=null, extra_round_null_ms=suffix_null,
            full_floor_ms=floor, extra_round_floor_ms=suffix_floor,
            passed=(counts == {4096: FULL, 8192: 0} and parity and slo and clean
                    and penalty <= BACKGROUND_LIMIT_MS and min(full) > floor and min(suffix) > suffix_floor))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--port", type=int, default=18905)
    args = p.parse_args()
    args.model = args.model.resolve(strict=True)
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True)
    args.ready_timeout, args.profile_seconds = 40, 32
    dump(args.out_dir / "protocol.json", dict(model=str(args.model), pool_order=POOLS,
        lengths=LENGTHS, rounds=FULL, checkpoint=PREFIX, trials=TRIALS, deadline_ms=DEADLINE_MS,
        pressure_offset_ms=OFFSET, minimum_floor_ms=MIN_GAIN_MS, background_limit_ms=BACKGROUND_LIMIT_MS,
        resume_slo_ms=RESUME_SLO_MS, workflow_slo_ms=WORKFLOW_SLO_MS * FULL,
        primary="paired small-minus-large over extra rounds, checked against same-pool contrasts",
        notes="same-length calibration; nested checkpoints, not independent workflows; no planner or cutover"))
    profiles, stages = {}, []
    for slots in sorted(set(POOLS)):
        print(f"Profile readback dose: {slots} slots", flush=True)
        out = args.out_dir / f"profile-{slots}"
        windows, profiles[slots] = run(args, out, slots, dtype="bfloat16",
            extra_args=("--attention-backend", "flashinfer"),
            kv_collect=lambda port, dst: collect(port, dst, period=0, profile=True))
        dump(out / "coverage.json", profile_coverage(out / "cuda.sqlite", windows))
    for period, slots in enumerate(POOLS):
        print(f"Unprofiled period {period}: {slots} slots", flush=True)
        out = args.out_dir / f"plain-{period}-{slots}"
        with server(args, out, slots):
            generate(args.port, 16000, 128, 8)
            stages.append(collect(args.port, out, period=period))
    dump(args.out_dir / "summary.json", assess(stages, profiles))


if __name__ == "__main__":
    main()
