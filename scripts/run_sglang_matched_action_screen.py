#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Screen pressure advance and KV residency in a common serving replay."""

import argparse
import math
from pathlib import Path
from statistics import median

from run_sglang_cutover_cost import RESUME_SLO_MS, WORKFLOW_SLO_MS, dump, generate, server
from run_sglang_pressure_frontier import LENGTHS, ROUNDS, replay
from run_sglang_priority_kv_mechanisms import profile_coverage, run

OFFSETS = (-150, -90, -40)
POOLS = (4096, 8192, 8192, 4096)
MATCH = .05
MIN_GAIN_MS = 5
BACKGROUND_LIMIT_MS = 5
ROLES = ("prime", "first", "pressure", "resume")


def collect(port, out, *, period, profile=False):
    rows, windows = {}, {}
    for length in LENGTHS[::(-1 if period % 2 else 1)]:
        for offset in OFFSETS[::(-1 if period % 2 else 1)]:
            key = f"{length}/{offset}"
            rows[key] = replay(port, length, offset, trial=1)
            windows.update({f"{key}/{i}": step["resume"] for i, step in enumerate(rows[key]["rounds"])})
            dump(out / "workflows.json", rows)
    if profile:
        dump(out / "requests.json", windows)
    return windows if profile else rows


def symptom(row):
    values = sorted((s["resume"]["first_ns"] - s["due_ns"]) / 1e6 for s in row["rounds"])
    return values[math.ceil(.95 * len(values)) - 1]


def assess(stages, profiles):
    result = {}
    for length in LENGTHS:
        cells = [[p[f"{length}/{o}"] for o in OFFSETS] for p in stages]
        base = [p[0] for p in cells]
        signatures = lambda row: tuple(r[key]["output_digest"] for r in row["rounds"] for key in ROLES)
        parity = len({signatures(r) for p in cells for r in p}) == 1
        differences = lambda x, y: x["workflow_ms"] - y["workflow_ms"]
        # Descriptive screen: two matched process orders, with a same-pool
        # workflow gap used as a conservative noise floor, not a CI.
        noise = max(MIN_GAIN_MS, *(abs(differences(cells[a][i], cells[b][i]))
                    for a, b in ((0, 3), (1, 2)) for i in range(len(OFFSETS))))
        kv_gains = [differences(base[a], base[b]) for a, b in ((0, 1), (3, 2))]
        def witness(pool, offset, *, positive):
            counts = [profiles[pool][f"{length}/{offset}/{i}"]["bytes"]
                      for i in range(ROUNDS)]
            return all((count > 0) == positive for count in counts)

        def action_gate(parents, candidates, gains, mechanism):
            slo = all(0 <= symptom(r) <= RESUME_SLO_MS and r["workflow_ms"] <= ROUNDS * WORKFLOW_SLO_MS
                      for r in (*parents, *candidates))
            penalty = max(b[key]["ttft_ms"] - a[key]["ttft_ms"]
                          for p, c in zip(parents, candidates, strict=True)
                          for a, b in zip(p["rounds"], c["rounds"], strict=True)
                          for key in ("first", "pressure"))
            return dict(gains_ms=gains, slo=slo, mechanism=mechanism, max_background_ttft_penalty_ms=penalty,
                        passes=parity and slo and mechanism and penalty <= BACKGROUND_LIMIT_MS
                        and min(gains) > noise)

        def no_overlap(rows):
            return all(s["pressure"]["completed_ns"] <= s["resume"]["submitted_ns"]
                       for r in rows for s in r["rounds"])

        kv = action_gate([base[0], base[3]], [base[1], base[2]], kv_gains,
                         no_overlap(base) and witness(4096, OFFSETS[0], positive=True)
                         and witness(8192, OFFSETS[0], positive=False))
        pressure = {}
        for i, offset in enumerate(OFFSETS[1:], 1):
            parents, candidates = [cells[1][i], cells[2][i]], [base[1], base[2]]
            overlap = [sum(s["pressure"]["submitted_ns"] < s["resume"]["submitted_ns"]
                           < s["pressure"]["completed_ns"] for s in r["rounds"]) for r in parents]
            screen = action_gate(parents, candidates, [differences(p, c) for p, c in zip(parents, candidates)],
                        no_overlap(candidates) and all(overlap) and witness(8192, offset, positive=False)
                        and witness(8192, OFFSETS[0], positive=False))
            pairs = [(symptom(p), symptom(k)) for p, k in zip(parents, [base[0], base[3]])]
            pressure[offset] = screen | dict(overlap_rounds=overlap, symptoms_ms=pairs,
                    matched=all(abs(a-b) <= MATCH * b for a, b in pairs))
        result[length] = dict(parity=parity, observed_floor_ms=noise, kv=kv, pressure=pressure,
                              matched_action_pair=kv["passes"] and any(
                                  r["passes"] and r["matched"] for r in pressure.values()))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--port", type=int, default=18902)
    args = p.parse_args()
    args.model = args.model.resolve(strict=True)
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True)
    args.ready_timeout, args.profile_seconds = 40, 28
    dump(args.out_dir / "protocol.json", dict(model=str(args.model), lengths=LENGTHS, rounds=ROUNDS,
         offsets_ms=OFFSETS, pool_order=POOLS, match_relative=MATCH, gain_min_ms=MIN_GAIN_MS,
         background_limit_ms=BACKGROUND_LIMIT_MS, resume_slo_ms=RESUME_SLO_MS,
         workflow_slo_ms=ROUNDS * WORKFLOW_SLO_MS, planner=False))
    profiles, stages = {}, []
    for slots in sorted(set(POOLS)):
        print(f"Independent mechanism profile: {slots}", flush=True)
        out = args.out_dir / f"profile-{slots}"
        windows, profiles[slots] = run(args, out, slots, dtype="bfloat16",
            extra_args=("--attention-backend", "flashinfer"),
            kv_collect=lambda port, dst: collect(port, dst, period=0, profile=True))
        dump(out / "coverage.json", profile_coverage(out / "cuda.sqlite", windows))
    for period, slots in enumerate(POOLS):
        print(f"Unprofiled period {period}: {slots}", flush=True)
        out = args.out_dir / f"plain-{period}-{slots}"
        with server(args, out, slots):
            generate(args.port, 16000, 128, 8)
            stages.append(collect(args.port, out, period=period))
    dump(args.out_dir / "summary.json", assess(stages, profiles))


if __name__ == "__main__":
    main()
