#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Counterbalance steady-state KV timings against same-pool process restarts."""

import argparse
from pathlib import Path
from statistics import median

from run_sglang_cutover_cost import RESUME_SLO_MS, SLOTS, WORKFLOW_SLO_MS, dump, server, workflow

LENGTHS = (1600, 1648, 1728, 1808)
ORDERS = ((0, 1, 1, 0), (1, 0, 0, 1))
REPEATS = 6
MIN_FAMILIES = 3


def assess_family(order, phases):
    if order not in ORDERS or len(phases) != 4 or any(len(p) != REPEATS for p in phases):
        raise ValueError("incomplete counterbalanced block")
    # Preserve negative differences and keep the process (not the request)
    # as the repeated treatment unit.
    def contrast(i, j):
        return median(x["workflow_ms"] - y["workflow_ms"]
                      for x, y in zip(phases[i], phases[j], strict=True))

    forward = [contrast(i, j) if order[i] == 0 else contrast(j, i)
               for i, j in ((0, 1), (2, 3))]
    null = {SLOTS[s]: contrast(*[i for i, v in enumerate(order) if v == s]) for s in (0, 1)}
    all_rows = [r for phase in phases for r in phase]
    parity = all(len({tuple(r["output_digest"] for r in phase[i]["phases"])
                      for phase in phases}) == 1 for i in range(REPEATS))
    slo = all(r["resume_ms"] <= RESUME_SLO_MS and r["workflow_ms"] <= WORKFLOW_SLO_MS
              for r in all_rows)
    return dict(order=[SLOTS[i] for i in order], parity=parity, slo=slo,
                direction_savings_ms=forward, balanced_savings_ms=sum(forward) / 2,
                same_pool_drift_ms=null,
                max_resume_ms=max(r["resume_ms"] for r in all_rows))


def confirm(families):
    if len(families) != len(LENGTHS):
        raise ValueError("confirmation requires every prespecified family")
    floor = max(abs(v) for row in families for v in row["same_pool_drift_ms"].values())
    passed = [row["length"] for row in families if row["parity"] and row["slo"]
              and min(row["direction_savings_ms"]) > floor]
    return dict(empirical_noise_floor_ms=floor, passing_families=passed,
                confirmed=len(passed) >= MIN_FAMILIES, families=families)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18821)
    args = parser.parse_args()
    args.model = args.model.resolve(strict=True)
    args.out_dir.mkdir(parents=True)
    dump(args.out_dir / "protocol.json", dict(
        lengths=LENGTHS, orders=[ORDERS[i % 2] for i in range(len(LENGTHS))],
        order_encoding=SLOTS, workflows_per_process=REPEATS, warmup_workflows=1,
        resume_slo_ms=RESUME_SLO_MS, workflow_slo_ms=WORKFLOW_SLO_MS,
        minimum_passing_families=MIN_FAMILIES, phase="steady-state only; no cutover billing",
        gate="both pair-order medians exceed maximum absolute same-pool median drift across all families"))
    families = []
    for index, length in enumerate(LENGTHS):
        order = ORDERS[index % 2]
        root = 49000 + index * 128
        folder = args.out_dir / str(length)
        folder.mkdir()
        phases = []
        for period, arm in enumerate(order):
            slots = SLOTS[arm]
            print(f"Family {length}, period {period+1}/4, KV slots {slots}", flush=True)
            out = folder / f"{period+1}-{slots}"
            with server(args, out, slots):
                workflow(args.port, root, length)
                rows = [workflow(args.port, root+4*(i+1), length) for i in range(REPEATS)]
                dump(out / "workflows.json", rows)
                phases.append(rows)
        result = dict(length=length, **assess_family(order, phases))
        dump(folder / "contrasts.json", result)
        families.append(result)
    dump(args.out_dir / "summary.json", confirm(families))


if __name__ == "__main__":
    main()
