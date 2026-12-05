#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Paired ablation of reusing wall timing from a paid CUDA ranking receipt."""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics as stats
import subprocess
import time
from pathlib import Path

from run_cuda_boundary_information import score
from run_cuda_confirmation_cost import SIZES as COST_SIZES
from run_cuda_diagnostic_probe import TARGETS as DIAGNOSTIC_SIZES, forecast, gain_us, point
from run_cuda_feedback_presentation import ROOT, _write_json, sha256_file
from run_cuda_precall_screen import observe
from run_cuda_probe_deploy import evaluator
from run_cuda_resident_probe import Resident
from run_cuda_selective_short_probe import CALIBRATION, FULL, MENU, PARENT

SIZES = (449, 601, 827, 1039, 1361, 1613, 1987, 2281)
SEEDS = (13411, 13417, 13421)
HORIZONS = (8_000, 16_000, 24_000, 40_000, 80_000)
ARMS = ("prior_only", "ranking_only", "ranking_plus_wall")


def wall_costs(samples, parent, candidates, full_pairs=FULL):
    """Remove one common preparation charge before extrapolating per config."""
    first = samples[0]
    warm = {c: [] for c in (parent, *candidates)}
    for row in samples:
        if not math.isfinite(row["host_s"]) or row["host_s"] <= 0:
            raise ValueError("invalid host duration")
    for row in samples[1:]:
        warm[row["config"]].append(row["host_s"])
    if any(not values for values in warm.values()):
        raise ValueError("missing warm samples for config")
    averages = {c: stats.mean(values) for c, values in warm.items()}
    setup = max(0.0, first["host_s"] - averages[first["config"]])
    return {c: setup + full_pairs * (averages[parent] + averages[c]) for c in candidates}


def pick(gross, costs):
    best = min(gross, key=lambda c: (costs[c] - gross[c], c))
    return best if gross[best] > costs[best] else None


def acquire(binary, size, candidates, seed, *, parent=PARENT):
    rng = random.Random(seed)
    rows = []
    with Resident(binary) as worker:
        start = time.perf_counter()
        for pair in range(2):
            order = [parent, *candidates]
            rng.shuffle(order)
            for c in order:
                before = time.perf_counter()
                us = worker.sample(c, size)
                host_s = time.perf_counter() - before
                if not math.isfinite(us) or us <= 0:
                    raise ValueError("invalid kernel timing")
                rows.append({"pair": pair, "size": size, "config": c, "us": us,
                             "correct": True, "host_s": host_s})
        elapsed = time.perf_counter() - start
    compare = evaluator(rows, (size,), seed)
    return {"wall_s": elapsed, "samples": rows,
            "effects": {c: compare(parent, c)[0] for c in candidates}}


def run(out, archive):
    prior = json.loads((archive / "protocol.json").read_text())
    binary, calibration = archive.resolve() / "row_sum", archive / "calibration.json"
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,pci.bus_id",
                                   "--format=csv,noheader"], text=True).strip()
    if (sha256_file(binary), gpu, tuple(prior["calibration"])) != (
        prior["binary_sha256"], prior["gpu"], CALIBRATION
    ):
        raise ValueError("calibration context mismatch")
    previous = (set(CALIBRATION) | set(prior["target_sizes"]) | set(prior["short_sizes"])
                | set(DIAGNOSTIC_SIZES) | {n-2 for n in DIAGNOSTIC_SIZES} | set(COST_SIZES))
    if set(SIZES) & previous:
        raise ValueError("evaluation sizes overlap previous experiments")
    cal = {tuple(r["config"]): r for r in json.loads(calibration.read_text())}
    if set(cal) != set(MENU):
        raise ValueError("calibration menu mismatch")
    out.mkdir(parents=True, exist_ok=False)
    _write_json(out / "protocol.json", {
        "schema": "routeinfra.cuda-rank-wall-reuse.v1", "gpu": gpu, "binary_sha256": prior["binary_sha256"],
        "calibration_sha256": sha256_file(calibration), "runner_sha256": sha256_file(Path(__file__)),
        "sizes": SIZES, "seeds": SEEDS, "horizons": HORIZONS, "arms": ARMS,
        "ranking_samples": 6, "confirmation_pairs": FULL,
        "primary": "paired mean net seconds: ranking_plus_wall minus ranking_only",
        "scope": "fresh workspace on already-ready worker; excludes startup and historical calibration",
        "audit": "independent full campaigns at same new shapes; same ranking receipt and acquisition cost for both ranking arms",
    })
    plans = {}
    for n in SIZES:
        for reuse in HORIZONS:
            fs = {c: forecast(cal[c]["full"], cal[c]["short"], n, reuse) for c in MENU}
            top = tuple(sorted(MENU, key=lambda c: (-point(fs[c]), c))[:2])
            plans[n, reuse] = (fs, top)
    _write_json(out / "frozen_plans.json", [
        {"size": n, "reuse": h, "forecast": list(fs.items()), "top": top}
        for (n, h), (fs, top) in plans.items()])
    order = [(n, cs, s) for n, cs in sorted({(n, tuple(sorted(top))) for (n, _), (_, top) in plans.items()})
             for s in SEEDS]
    random.Random(13400).shuffle(order)
    print("Plans frozen; collecting shared six-sample rank and wall receipts.", flush=True)
    receipts = {(n, cs, s): acquire(binary, n, cs, s+n) for n, cs, s in order}
    _write_json(out / "ranking.json", [
        {"key": key, **r, "effects": list(r["effects"].items())} for key, r in receipts.items()])
    decisions = []
    for (n, reuse), (fs, top) in plans.items():
        history = {c: fs[c]["cost"] for c in top}
        for s in SEEDS:
            r = receipts[n, tuple(sorted(top)), s]
            gross = {c: gain_us(r["effects"][c]) * reuse / 1e6 for c in top}
            wall = wall_costs(r["samples"], PARENT, top)
            for arm, g, costs, fee in (
                ("prior_only", {c: fs[c]["gross"] for c in top}, history, 0.0),
                ("ranking_only", gross, history, r["wall_s"]),
                ("ranking_plus_wall", gross, wall, r["wall_s"]),
            ):
                decisions.append({
                    "size": n, "reuse": reuse, "seed": s, "arm": arm, "gross_s": list(g.items()),
                    "forecast_cost_s": list(costs.items()), "acquisition_s": fee, "selected": pick(g, costs),
                })
    _write_json(out / "frozen_decisions.json", decisions)
    print("Decisions frozen; auditing full confirmation independently.", flush=True)
    held = {(n, s): {} for n in SIZES for s in SEEDS}
    hold_order = [(n, c, s) for n in SIZES for c in MENU for s in SEEDS]
    random.Random(14500).shuffle(hold_order)
    for n, c, s in hold_order:
        held[n, s][c] = observe(binary, PARENT, c, (n,), FULL, 2000+s+n)[0]
    _write_json(out / "holdout.json", [{"key": k, "receipts": list(v.items())} for k, v in held.items()])
    audit = [{**d, **score(d["selected"], d["acquisition_s"], held[d["size"], d["seed"]], d["reuse"])}
             for d in decisions]
    _write_json(out / "audit.json", audit)
    summary = {}
    for arm in ARMS:
        rows = [r for r in audit if r["arm"] == arm]
        summary[arm] = {"rows": len(rows), "mean_net_s": stats.mean(r["net_s"] for r in rows),
                        "mean_acquisition_s": stats.mean(r["acquisition_s"] for r in rows),
                        "missed": sum(r["missed"] for r in rows), "opportunities": sum(r["opportunity"] for r in rows),
                        "unprofitable": sum(r["unprofitable_confirmation"] for r in rows)}
    errors = []
    for (n, cs, s), r in receipts.items():
        wall = wall_costs(r["samples"], PARENT, cs)
        for c in cs:
            historical = forecast(cal[c]["full"], cal[c]["short"], n, 1)["cost"]
            errors.append({"size": n, "config": c, "seed": s, "historical_s": historical,
                           "reuse_s": wall[c], "actual_s": held[n, s][c]["wall_s"]})
    _write_json(out / "forecast_errors.json", errors)
    summary["forecast_mean_abs_s"] = {
        k: stats.mean(abs(r[k] - r["actual_s"]) for r in errors) for k in ("historical_s", "reuse_s")
    }
    previous_rows = [r for r in audit if r["arm"] == "ranking_only"]
    changed_rows = [r for r in audit if r["arm"] == "ranking_plus_wall"]
    delta = []
    for a, b in zip(previous_rows, changed_rows, strict=True):
        delta.append(b["net_s"] - a["net_s"])
    summary["paired"] = {"changed": sum(a["selected"] != b["selected"]
                                       for a, b in zip(previous_rows, changed_rows, strict=True)),
                         "improved": sum(d > 0 for d in delta), "worsened": sum(d < 0 for d in delta),
                         "mean_delta_s": stats.mean(delta), "ranking_samples": 6 * len(receipts),
                         "held_samples": 2 * FULL * len(hold_order)}
    _write_json(out / "summary.json", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, default=ROOT / "benchmark_results/cuda-selective-short-20261204")
    cli.add_argument("--output", required=True, type=Path)
    opt = cli.parse_args()
    run(opt.output, opt.archive)
