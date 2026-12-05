#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Cost-accounted diagnostic acquisition: ranking, kernel gain, or confirmation wall."""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import subprocess
import time
from pathlib import Path

from run_cuda_boundary_information import score
from run_cuda_feedback_presentation import ROOT, _write_json, sha256_file
from run_cuda_precall_screen import observe
from run_cuda_probe_deploy import GAIN, evaluator
from run_cuda_resident_probe import Resident
from run_cuda_selective_short_probe import CALIBRATION, FULL, MENU, PARENT

TARGETS = (577, 997, 1279, 1607, 1901, 2161)
HORIZONS = (8_000, 16_000, 24_000, 40_000, 80_000)
SEEDS = (811, 827, 853)
ARMS = ("prior", "fixed_gain", "targeted", "targeted_selective", "fixed_rank", "fixed_cost")


def gain_us(e, bound=None):
    if bound is not None:
        return e["parent_median_us"] * (1 - 1/e[bound]) if e[bound] > GAIN else 0.0
    return e["parent_median_us"] - e["probe_median_us"] if e["lower95"] > GAIN else 0.0


def forecast(full, short, n, reuse):
    entries = []
    for a, b in zip(full, short, strict=True):
        e = a["effect"]
        if e["size"] != b["effect"]["size"]:
            raise ValueError("misaligned calibration")
        scale = (n / e["size"]) ** 2
        units = reuse * scale / 1e6
        entries.append((abs(n-e["size"]), units * gain_us(e), units * gain_us(e, "lower95"),
                        units * gain_us(e, "upper95"), scale * a["wall_s"], scale * b["wall_s"],
                        a["wall_s"] / b["wall_s"]))
    _, gross, _, _, cost, _, _ = min(entries)
    return {"gross": gross, "cost": cost, "gross_low": min(gross, *(e[2] for e in entries)),
            "gross_high": max(gross, *(e[3] for e in entries)),
            "cost_low": min(e[4] for e in entries), "cost_high": max(e[4] for e in entries),
            "short_max": max(e[5] for e in entries), "wall_ratio": statistics.median(e[6] for e in entries)}


def point(f):
    return f["gross"] - f["cost"]


def plan(fs):
    first, second, *_ = sorted(fs, key=lambda c: (-point(fs[c]), c))
    a, b = fs[first], fs[second]
    # Hold non-intervened factors fixed. A rank probe can prevent a mistaken
    # selection only when the rival can beat both the nominee and stopping.
    optimize = {
        "gain": (a["cost"] - a["gross_low"] if point(a) > 0 else a["gross_high"] - a["cost"]),
        "cost": (a["cost_high"] - a["gross"] if point(a) > 0 else a["gross"] - a["cost_low"]),
        "rank": min(b["gross_high"] - b["cost"], b["gross_high"] - b["cost"]
                    - (a["gross_low"] - a["cost"])),
    }
    optimize = {k: max(0.0, v) for k, v in optimize.items()}
    axis = max(optimize, key=optimize.get)
    price = max(a["short_max"], b["short_max"]) if axis == "rank" else a["short_max"]
    return first, second, axis, optimize, optimize[axis] > price


def acquire(binary, n, first, second, seed, rank):
    configs = (PARENT, first, second) if rank else (PARENT, first)
    rng = random.Random(seed)
    rows = []
    with Resident(binary) as worker:
        start = time.perf_counter()
        for pair in range(6 // len(configs)):
            schedule = list(configs)
            rng.shuffle(schedule)
            for c in schedule:
                us = worker.sample(c, n)
                if not math.isfinite(us) or us <= 0:
                    raise ValueError("invalid CUDA timing")
                rows.append({"pair": pair, "size": n, "config": c, "us": us, "correct": True})
        wall_s = time.perf_counter() - start
    compare = evaluator(rows, (n,), seed)
    return {"wall_s": wall_s, "samples": rows,
            "effects": {c: compare(PARENT, c)[0] for c in configs[1:]}}


def choose(axis, fs, first, second, evidence, reuse, target):
    a = fs[first]
    if axis == "prior":
        return first if point(a) > 0 else None
    if axis == "cost":
        cost = evidence["wall_s"] * a["wall_ratio"] * (target / (target - 2)) ** 2
        return first if a["gross"] > cost else None
    candidates = (first, second) if axis == "rank" else (first,)
    nets = {c: reuse * gain_us(evidence["effects"][c]) / 1e6 - fs[c]["cost"] for c in candidates}
    best = min(nets, key=lambda c: (-nets[c], c))
    return best if nets[best] > 0 else None


def run(out, archive):
    prior = json.loads((archive / "protocol.json").read_text())
    binary, calibration = archive.resolve() / "row_sum", archive / "calibration.json"
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,pci.bus_id",
                                   "--format=csv,noheader"], text=True).strip()
    if (sha256_file(binary), gpu) != (prior["binary_sha256"], prior["gpu"]):
        raise ValueError("calibration context mismatch")
    if (set(TARGETS) | {n-2 for n in TARGETS}) & (
        set(prior["short_sizes"]) | set(prior["target_sizes"]) | set(CALIBRATION)
    ):
        raise ValueError("design overlaps the old experiment")
    cal = {tuple(r["config"]): r for r in json.loads(calibration.read_text())}
    if set(cal) != set(MENU):
        raise ValueError("calibration menu mismatch")
    out.mkdir(parents=True, exist_ok=False)
    _write_json(out / "protocol.json", {
        "schema": "routeinfra.cuda-diagnostic-probe.v1", "gpu": gpu, "binary_sha256": prior["binary_sha256"],
        "calibration_sha256": sha256_file(calibration), "runner_sha256": sha256_file(Path(__file__)),
        "calibration": CALIBRATION, "targets": TARGETS, "short_sizes": [n-2 for n in TARGETS],
        "horizons": HORIZONS, "seeds": SEEDS, "arms": ARMS, "short_samples": 6,
        "full_pairs": FULL, "primary_contrast": "targeted minus fixed_gain, net wall time per decision",
        "cost_scope": "actual resident acquisition and full confirmation; startup and historical calibration excluded",
        "crossovers": "three pairs for gain/cost; two triplets for ranking; matched sample cap, not matched precision or wall",
    })
    plans, requests = [], set()
    for n in TARGETS:
        for reuse in HORIZONS:
            fs = {c: forecast(cal[c]["full"], cal[c]["short"], n, reuse) for c in MENU}
            first, second, axis, upside, buy = plan(fs)
            plans.append((n, reuse, fs, first, second, axis, upside, buy))
            requests.update({(n, first, None), (n, first, second)})
    _write_json(out / "frozen_plans.json", [
        {"size": n, "reuse": reuse, "forecasts": list(fs.items()), "first": a, "second": b,
         "axis": axis, "upside": upside, "selective_buy": buy}
        for n, reuse, fs, a, b, axis, upside, buy in plans])
    print("Diagnostic choices frozen; running same-budget paired acquisitions.", flush=True)
    acquired = {}
    order = [(n, a, b, seed) for n, a, b in sorted(requests, key=lambda t: (t[0], t[1], t[2] or ()))
             for seed in SEEDS]
    random.Random(401).shuffle(order)
    for n, a, b, seed in order:
        acquired[n, a, b, seed] = acquire(binary, n-2, a, b, seed, b is not None)
    _write_json(out / "acquisitions.json", [
        {"key": k, **r, "effects": list(r["effects"].items())} for k, r in acquired.items()])
    decisions = []
    for n, reuse, fs, a, b, axis, _, buy in plans:
        for seed in SEEDS:
            for arm, method in zip(ARMS, ("prior", "gain", axis, axis if buy else "prior", "rank", "cost")):
                receipt = None if method == "prior" else acquired[n, a, b if method == "rank" else None, seed]
                decisions.append({"size": n, "reuse": reuse, "seed": seed, "arm": arm, "method": method,
                                  "selected": choose(method, fs, a, b, receipt, reuse, n),
                                  "acquisition_s": receipt["wall_s"] if receipt else 0.0})
    _write_json(out / "frozen_decisions.json", decisions)
    print("Decisions frozen; measuring independent full confirmations.", flush=True)
    held = {n: {} for n in TARGETS}
    for i, candidate in enumerate(MENU):
        for r in observe(binary, PARENT, candidate, TARGETS, FULL, 8101+17*i):
            held[r["effect"]["size"]][candidate] = r
    _write_json(out / "holdout.json", {n: list(rs.items()) for n, rs in held.items()})
    audit = [{**d, **score(d["selected"], d["acquisition_s"], held[d["size"]], d["reuse"])} for d in decisions]
    _write_json(out / "audit.json", audit)
    summary = {}
    for arm in ARMS:
        rows = [r for r in audit if r["arm"] == arm]
        summary[arm] = {
            "rows": len(rows), "mean_net_s": statistics.mean(r["net_s"] for r in rows),
            "mean_acquisition_s": statistics.mean(r["acquisition_s"] for r in rows),
            "methods": {a: sum(r["method"] == a for r in rows) for a in ("prior", "gain", "rank", "cost")},
            "opportunities": sum(r["opportunity"] for r in rows), "missed": sum(r["missed"] for r in rows),
            "unprofitable_full": sum(r["unprofitable_confirmation"] for r in rows),
        }
    _write_json(out / "summary.json", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, default=ROOT / "benchmark_results/cuda-selective-short-20261204")
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    run(args.output, args.archive)
