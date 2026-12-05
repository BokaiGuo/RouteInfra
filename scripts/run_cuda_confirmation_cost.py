#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Test phase-aware wall forecasts on fresh row-sum sizes and price their use."""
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
from run_cuda_diagnostic_probe import TARGETS as DIAGNOSTIC_SIZES, forecast, point
from run_cuda_feedback_presentation import ROOT, _write_json, sha256_file
from run_cuda_precall_screen import observe
from run_cuda_resident_probe import Resident
from run_cuda_selective_short_probe import CALIBRATION, FULL, MENU, PARENT, SHORT

SIZES = (481, 733, 1091, 1447, 1823, 2243)
SEEDS = (9041, 9049, 9059)
HORIZONS = (8_000, 16_000, 24_000, 40_000, 80_000)
ARMS = ("prior_only", "historical_ratio", "setup_marginal")


def predict(pair_times, historical, ratio, full=FULL):
    """Forecast the same-size fresh workspace campaign from its short analog."""
    if (not 2 <= len(pair_times) <= full
            or any(not math.isfinite(t) or t <= 0 for t in (*pair_times, historical, ratio))):
        raise ValueError("invalid wall receipts")
    warm = stats.mean(pair_times[1:])
    return {"prior_only": historical,
            "historical_ratio": ratio * sum(pair_times),
            "setup_marginal": pair_times[0] + (full - 1) * warm}


def timed_short(binary, candidate, n, seed):
    rng = random.Random(seed)
    pairs = []
    samples = []
    with Resident(binary) as worker:
        start = time.perf_counter()
        for i in range(SHORT):
            pair_start = time.perf_counter()
            schedule = [PARENT, candidate]
            rng.shuffle(schedule)
            for c in schedule:
                elapsed = worker.sample(c, n)
                if not math.isfinite(elapsed) or elapsed <= 0:
                    raise ValueError("invalid kernel timing")
                samples.append({"pair": i, "config": c, "kernel_us": elapsed, "correct": True})
            pairs.append(time.perf_counter() - pair_start)
        total = time.perf_counter() - start
    return {"pair_s": pairs, "wall_s": total, "samples": samples}


def run(out, archive):
    protocol = json.loads((archive / "protocol.json").read_text())
    binary = archive.resolve() / "row_sum"
    context = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,pci.bus_id",
                                       "--format=csv,noheader"], text=True).strip()
    if (sha256_file(binary), context, tuple(protocol["calibration"])) != (
        protocol["binary_sha256"], protocol["gpu"], CALIBRATION
    ):
        raise ValueError("calibration context mismatch")
    if set(SIZES) & (set(CALIBRATION) | set(protocol["target_sizes"]) | set(protocol["short_sizes"])
                     | set(DIAGNOSTIC_SIZES) | {n-2 for n in DIAGNOSTIC_SIZES}):
        raise ValueError("evaluation sizes overlap previous experiments")
    calibration = archive / "calibration.json"
    cal = {tuple(r["config"]): r for r in json.loads(calibration.read_text())}
    if set(cal) != set(MENU):
        raise ValueError("calibration menu mismatch")
    out.mkdir(parents=True, exist_ok=False)
    _write_json(out / "protocol.json", {
        "schema": "routeinfra.cuda-confirmation-cost.v1", "gpu": context,
        "binary_sha256": protocol["binary_sha256"], "calibration_sha256": sha256_file(calibration),
        "runner_sha256": sha256_file(Path(__file__)), "calibration": CALIBRATION,
        "sizes": SIZES, "seeds": SEEDS, "horizons": HORIZONS, "arms": ARMS,
        "short_pairs": SHORT, "full_pairs": FULL,
        "prediction_metric": "paired absolute error versus independent full confirmation",
        "decision_metric": "net seconds after paid short and full wall costs",
        "cost_scope": "already-resident worker; first request includes shape preparation; startup excluded",
        "decision_control": "same prior nominee and prior projected gross savings; vary only cost forecaster",
    })
    order = [(n, c, s) for n in SIZES for c in MENU for s in SEEDS]
    random.Random(9040).shuffle(order)
    print("Protocol frozen; timing setup-inclusive and warm pairs on fresh sizes.", flush=True)
    shorts = {}
    predictions = {}
    for n, c, s in order:
        row = timed_short(binary, c, n, s+n)
        shorts[n, c, s] = row
        f = forecast(cal[c]["full"], cal[c]["short"], n, 1)
        predictions[n, c, s] = predict(row["pair_s"], f["cost"], f["wall_ratio"])
    decisions = []
    for n in SIZES:
        for reuse in HORIZONS:
            fs = {c: forecast(cal[c]["full"], cal[c]["short"], n, reuse) for c in MENU}
            nominee = min(MENU, key=lambda c: (-point(fs[c]), c))
            gross = fs[nominee]["gross"]
            for s in SEEDS:
                for arm, cost in predictions[n, nominee, s].items():
                    decisions.append({"arm": arm, "size": n, "seed": s, "reuse": reuse,
                                      "nominee": nominee, "predicted_gross_s": gross,
                                      "predicted_full_s": cost, "selected": nominee if gross > cost else None,
                                      "acquisition_s": 0.0 if arm == "prior_only" else shorts[n, nominee, s]["wall_s"]})
    _write_json(out / "short_receipts.json", [{"key": k, **v} for k, v in shorts.items()])
    _write_json(out / "frozen_predictions.json", [{"key": k, **v} for k, v in predictions.items()])
    _write_json(out / "frozen_decisions.json", decisions)
    print("Forecasts and decisions frozen; running independent 12-pair confirmations.", flush=True)
    held = {(n, s): {} for n in SIZES for s in SEEDS}
    errors = []
    random.Random(10030).shuffle(order)
    for n, c, s in order:
        row = observe(binary, PARENT, c, (n,), FULL, s+n+1200)[0]
        held[n, s][c] = row
        actual = row["wall_s"]
        for arm, prediction in predictions[n, c, s].items():
            errors.append({"arm": arm, "size": n, "seed": s, "config": c, "actual_s": actual,
                           "predicted_s": prediction, "absolute_s": abs(prediction-actual),
                           "signed_s": prediction-actual})
    _write_json(out / "holdout.json", [{"key": k, "receipts": list(v.items())} for k, v in held.items()])
    audit = [{**d, **score(d["selected"], d["acquisition_s"], held[d["size"], d["seed"]], d["reuse"])}
             for d in decisions]
    _write_json(out / "forecast_errors.json", errors)
    _write_json(out / "audit.json", audit)
    summary = {}
    for arm in ARMS:
        arm_errors = [r for r in errors if r["arm"] == arm]
        rows = [r for r in audit if r["arm"] == arm]
        summary[arm] = {
            "predictions": len(arm_errors), "mean_abs_error_s": stats.mean(r["absolute_s"] for r in arm_errors),
            "mean_signed_error_s": stats.mean(r["signed_s"] for r in arm_errors),
            "mean_net_s": stats.mean(r["net_s"] for r in rows), "missed": sum(r["missed"] for r in rows),
            "opportunities": sum(r["opportunity"] for r in rows),
            "unprofitable_full": sum(r["unprofitable_confirmation"] for r in rows),
        }
    _write_json(out / "summary.json", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, default=ROOT / "benchmark_results/cuda-selective-short-20261204")
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    run(args.output, args.archive)
