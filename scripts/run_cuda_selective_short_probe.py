#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prospective selective acquisition replay on CUDA unsigned row reduction."""
from __future__ import annotations

import argparse
import statistics
import subprocess
from pathlib import Path

from run_cuda_boundary_information import choose_short, score
from run_cuda_feedback_presentation import ROOT, _write_json, sha256_file
from run_cuda_precall_screen import observe
from run_cuda_probe_deploy import GAIN

PARENT = (1, 128)
MENU = ((2, 32), (2, 128), (2, 256))
CALIBRATION = (641, 1153, 1793)
TARGETS = (513, 1021, 1531, 2003)
HORIZONS = (5_000, 12_000, 24_000, 48_000, 96_000)
SEEDS = (6209, 6217, 6257)
SHORT, FULL = 3, 12
ARMS = ("prior_only", "always_short", "selective_short")


def forecast(rows, shorts, n, reuse):
    points, lowers, uppers, short_costs = [], [], [], []
    costs = []
    for row, short in zip(rows, shorts, strict=True):
        e = row["effect"]
        if short["effect"]["size"] != e["size"]:
            raise ValueError("calibration sizes do not match")
        scale = (n / e["size"]) ** 2
        factor = reuse * scale / 1e6
        cost = row["wall_s"] * scale
        costs.append(cost)
        short_costs.append(short["wall_s"] * scale)
        points.append((abs(n-e["size"]), factor * (
            e["parent_median_us"] - e["probe_median_us"] if e["lower95"] > GAIN else 0
        ) - cost, cost))
        for dest, bound in ((lowers, e["lower95"]), (uppers, e["upper95"])):
            gross = factor * e["parent_median_us"] * (1 - 1/bound) if bound > GAIN else 0
            dest.append(gross)
    _, point, full_cost = min(points)
    return {"point_s": point, "lower_s": min(min(lowers)-max(costs), point),
            "upper_s": max(max(uppers)-min(costs), point),
            "full_cost_s": full_cost, "short_ceiling_s": max(short_costs)}


def trigger(lower, upper, short_cost, prior_confirms):
    """Buy only if sign can flip and upside of correcting prior beats price."""
    if lower > 0 or upper <= 0:
        return False
    recoverable = -lower if prior_confirms else upper
    return recoverable > short_cost


def run(out: Path, arch: str):
    source = ROOT / "examples/performance_evolution/row_sum_probe.cu"
    out.mkdir(parents=True, exist_ok=False)
    binary = out.resolve() / "row_sum"
    command = ["nvcc", "-O3", f"-arch={arch}", str(source), "-o", str(binary)]
    subprocess.run(command, check=True, timeout=90)
    _write_json(out / "protocol.json", {
        "schema": "routeinfra.cuda-selective-short-probe.v1", "operator": "uint32 modular row sum",
        "source_sha256": sha256_file(source), "binary_sha256": sha256_file(binary),
        "runner_sha256": sha256_file(Path(__file__)), "compile": command,
        "gpu": subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,pci.bus_id",
                                       "--format=csv,noheader"], text=True).strip(),
        "parent": PARENT, "menu": MENU, "calibration": CALIBRATION, "target_sizes": TARGETS,
        "short_sizes": [n-2 for n in TARGETS], "horizons": HORIZONS, "seeds": SEEDS,
        "arms": ARMS, "short_pairs": SHORT, "full_pairs": FULL,
        "qualification": GAIN, "primary_metric": "mean net seconds after short acquisition and full confirmation",
        "short_trigger": "forecast straddles zero and max recoverable loss vs prior action exceeds max scaled short cost",
        "forecast": "size-squared scale; nearest point estimate; envelopes across calibration sizes and paired bounds are heuristics",
        "cost_scope": "resident benchmark wall; calibration and worker startup excluded",
    })
    print("Protocol frozen. Collecting row-sum receipts for the new operator.", flush=True)
    full = {c: observe(binary, PARENT, c, CALIBRATION, FULL, 100+17*i) for i, c in enumerate(MENU)}
    short = {c: observe(binary, PARENT, c, CALIBRATION, SHORT, 200+17*i) for i, c in enumerate(MENU)}
    _write_json(out / "calibration.json", [
        {"config": c, "short": short[c], "full": full[c]} for c in MENU])
    plans = []
    for n in TARGETS:
        for reuse in HORIZONS:
            forecasts = {c: forecast(full[c], short[c], n, reuse) for c in MENU}
            nominee = min(MENU, key=lambda c: (-forecasts[c]["point_s"], c))
            f = forecasts[nominee]
            prior_pick = f["point_s"] > 0
            acquire = trigger(f["lower_s"], f["upper_s"], f["short_ceiling_s"], prior_pick)
            plans.append({"size": n, "reuse": reuse, "nominee": nominee, "prior_pick": prior_pick,
                          "acquire": acquire, "forecast": f, "all_forecasts": list(forecasts.items())})
    _write_json(out / "frozen_triggers.json", plans)
    measurements = {}
    for n, c in sorted({(p["size"], p["nominee"]) for p in plans}):
        for seed in SEEDS:
            measurements[n, c, seed] = observe(binary, PARENT, c, (n-2,), SHORT, seed+n)[0]
    _write_json(out / "short_receipts.json", [
        {"target": n, "config": c, "seed": s, "receipt": row}
        for (n, c, s), row in measurements.items()])
    decisions = []
    for p in plans:
        n, c, reuse = p["size"], p["nominee"], p["reuse"]
        for seed in SEEDS:
            row = measurements[n, c, seed]
            candidate = c if choose_short(row, reuse, p["forecast"]["full_cost_s"]) else None
            prior = c if p["prior_pick"] else None
            for arm in ARMS:
                buy = arm == "always_short" or (arm == "selective_short" and p["acquire"])
                decisions.append({"size": n, "reuse": reuse, "seed": seed, "arm": arm,
                                  "selected": candidate if buy else prior, "acquired": buy,
                                  "acquisition_s": row["wall_s"] if buy else 0})
    _write_json(out / "frozen_decisions.json", decisions)
    print("Decisions frozen. Confirming the full menu on untouched target sizes.", flush=True)
    audit_rows = {n: {} for n in TARGETS}
    for i, c in enumerate(MENU):
        for row in observe(binary, PARENT, c, TARGETS, FULL, 7001+31*i):
            audit_rows[row["effect"]["size"]][c] = row
    _write_json(out / "holdout.json", {n: list(rows.items()) for n, rows in audit_rows.items()})
    audit = [{**d, **score(d["selected"], d["acquisition_s"], audit_rows[d["size"]], d["reuse"])}
             for d in decisions]
    _write_json(out / "audit.json", audit)
    summary = {}
    for arm in ARMS:
        rows = [r for r in audit if r["arm"] == arm]
        summary[arm] = {
            "cells": len(rows), "bought_short": sum(r["acquired"] for r in rows),
            "mean_net_s": statistics.mean(r["net_s"] for r in rows),
            "missed": sum(r["missed"] for r in rows), "opportunities": sum(r["opportunity"] for r in rows),
            "unprofitable_full": sum(r["unprofitable_confirmation"] for r in rows),
            "mean_acquisition_s": statistics.mean(r["acquisition_s"] for r in rows),
        }
    _write_json(out / "summary.json", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--arch", default="sm_120")
    args = cli.parse_args()
    run(args.output, args.arch)
