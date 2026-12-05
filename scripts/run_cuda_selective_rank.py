#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Frozen rank-purchase gate on CUDA unsigned row maximum."""
from __future__ import annotations

import argparse
import random
import statistics
import subprocess
from pathlib import Path

from run_cuda_boundary_information import score
from run_cuda_diagnostic_probe import forecast, gain_us, point
from run_cuda_feedback_presentation import ROOT, _write_json, sha256_file
from run_cuda_precall_screen import observe
from run_cuda_rank_wall_reuse import acquire, pick, wall_costs
from run_cuda_selective_short_probe import FULL, MENU, PARENT, SHORT

CAL = (521, 967, 1399, 1921)
TARGETS = (383, 643, 881, 1087, 1267, 1571, 1789, 2111)
HORIZONS = (8_000, 16_000, 24_000, 48_000, 96_000, 192_000)
SEEDS = (17231, 17239, 17257)
ARMS = ("prior_only", "selective_rank", "always_rank")


def rank_gate(fs):
    lead, rival, *_ = sorted(fs, key=lambda c: (-point(fs[c]), c))
    a, b = fs[lead], fs[rival]
    # A rank acquisition is justified by an alternative, not merely by
    # uncertainty about whether the leading candidate should be confirmed.
    rival_high = b["gross_high"] - b["cost_low"]
    prior_floor = max(0.0, a["gross_low"] - a["cost_high"]) if point(a) > 0 else 0.0
    upside = max(0.0, rival_high - prior_floor)
    fee = max(a["short_max"], b["short_max"])
    return (lead, rival), upside > fee, upside, fee


def run(out, arch):
    out.mkdir(parents=True, exist_ok=False)
    source = ROOT / "examples/performance_evolution/row_sum_probe.cu"
    binary = out.resolve() / "row_max"
    cmd = ["nvcc", "-O3", f"-arch={arch}", "-DROUTEINFRA_ROW_MAX", str(source), "-o", str(binary)]
    subprocess.run(cmd, check=True, timeout=90)
    _write_json(out / "protocol.json", {
        "schema": "routeinfra.cuda-selective-rank.v1", "operator": "uint32 row maximum",
        "gpu": subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,pci.bus_id",
                                       "--format=csv,noheader"], text=True).strip(),
        "compile": cmd, "source_sha256": sha256_file(source), "binary_sha256": sha256_file(binary),
        "runner_sha256": sha256_file(Path(__file__)),
        "calibration": CAL, "targets": TARGETS, "horizons": HORIZONS, "seeds": SEEDS,
        "menu": MENU, "parent": PARENT, "arms": ARMS, "short_samples": 6, "full_pairs": FULL,
        "rule": "buy iff rival optimistic net minus nonnegative incumbent forecast floor exceeds max short cost",
        "primary": "paired net time after acquisition and confirmation, selective_rank minus prior_only",
        "scope": "already-ready resident worker; charge acquisition and fresh-workspace confirmation; exclude calibration",
    })
    print("Protocol frozen. Collecting row-max calibration.", flush=True)
    cal = {c: {"full": observe(binary, PARENT, c, CAL, FULL, 1700+i*17),
               "short": observe(binary, PARENT, c, CAL, SHORT, 1800+i*17)}
           for i, c in enumerate(MENU)}
    _write_json(out / "calibration.json", list(cal.items()))
    plans = {}
    for n in TARGETS:
        for h in HORIZONS:
            fs = {c: forecast(cal[c]["full"], cal[c]["short"], n, h) for c in MENU}
            top, buy, upside, fee = rank_gate(fs)
            plans[n, h] = (fs, top, buy, upside, fee)
    _write_json(out / "frozen_plans.json", [
        {"size": n, "reuse": h, "top": top, "buy": buy, "upside_s": upside,
         "fee_s": fee, "forecasts": list(fs.items())}
        for (n, h), (fs, top, buy, upside, fee) in plans.items()])
    print("Purchase gates frozen. Acquiring shared ranking receipts.", flush=True)
    order = [(n, cs, s) for n, cs in sorted({(n, tuple(sorted(p[1]))) for (n, _), p in plans.items()})
             for s in SEEDS]
    random.Random(1701).shuffle(order)
    measured = {(n, cs, s): acquire(binary, n, cs, s+n) for n, cs, s in order}
    _write_json(out / "ranking.json", [
        {"key": k, **r, "effects": list(r["effects"].items())} for k, r in measured.items()])
    decisions = []
    for (n, h), (fs, top, buy, _, _) in plans.items():
        prior = pick({c: fs[c]["gross"] for c in top}, {c: fs[c]["cost"] for c in top})
        for s in SEEDS:
            r = measured[n, tuple(sorted(top)), s]
            ranked = pick({c: h * gain_us(r["effects"][c]) / 1e6 for c in top},
                          wall_costs(r["samples"], PARENT, top))
            for arm in ARMS:
                acquire_rank = arm == "always_rank" or (arm == "selective_rank" and buy)
                decisions.append({"size": n, "reuse": h, "seed": s, "arm": arm, "top": top,
                                  "bought": acquire_rank, "selected": ranked if acquire_rank else prior,
                                  "acquisition_s": r["wall_s"] if acquire_rank else 0.0})
    _write_json(out / "frozen_decisions.json", decisions)
    print("Decisions frozen. Running independent full-menu CUDA confirmations.", flush=True)
    held = {(n, s): {} for n in TARGETS for s in SEEDS}
    order = [(n, c, s) for n in TARGETS for c in MENU for s in SEEDS]
    random.Random(1901).shuffle(order)
    for n, c, s in order:
        held[n, s][c] = observe(binary, PARENT, c, (n,), FULL, n+s+2100)[0]
    _write_json(out / "holdout.json", [{"key": k, "receipts": list(v.items())} for k, v in held.items()])
    audit = [{**d, **score(d["selected"], d["acquisition_s"], held[d["size"], d["seed"]], d["reuse"])}
             for d in decisions]
    _write_json(out / "audit.json", audit)
    summary = {}
    for arm in ARMS:
        rows = [r for r in audit if r["arm"] == arm]
        summary[arm] = {
            "rows": len(rows), "purchases": sum(r["bought"] for r in rows),
            "mean_net_s": statistics.mean(r["net_s"] for r in rows),
            "mean_acquisition_s": statistics.mean(r["acquisition_s"] for r in rows),
            "missed": sum(r["missed"] for r in rows),
            "opportunities": sum(r["opportunity"] for r in rows),
            "unprofitable": sum(r["unprofitable_confirmation"] for r in rows),
        }
        if arm != "prior_only":
            base = [r for r in audit if r["arm"] == "prior_only"]
            paired = list(zip(rows, base, strict=True))
            summary[arm].update(
                changed=sum(a["selected"] != b["selected"] for a, b in paired),
                mean_paired_delta_s=statistics.mean(a["net_s"]-b["net_s"] for a, b in paired),
                mean_free_decision_delta_s=statistics.mean(
                    a["confirmation_net_s"]-b["confirmation_net_s"] for a, b in paired),
            )
    summary["samples"] = {"rank": 6*len(measured), "held": 2*FULL*len(order)}
    _write_json(out / "summary.json", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--arch", default="sm_120")
    args = cli.parse_args()
    run(args.output, args.arch)
