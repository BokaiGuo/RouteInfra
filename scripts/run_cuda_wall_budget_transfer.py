#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Transfer a reuse-gated discovery policy from row-max to transpose."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import statistics as stats
import subprocess

from audit_cuda_switch_support_shift import interval
from run_cuda_budgeted_discovery import FULL
from run_cuda_feedback_presentation import ROOT, _write_json, sha256_file
from run_cuda_resident_probe import Resident, campaign

INCUMBENT, CHALLENGER = (3, 16), (3, 32)
CAL = (233, 719, 1207, 1681, 2179, 2663, 3167, 3559)
TEST = (347, 467, 593, 839, 959, 1081, 1321, 1441, 1561, 1807,
        1931, 2053, 2293, 2411, 2539, 2789, 3041, 3299, 3433)
SEEDS = (31703, 31711, 31721)
HORIZONS = (8_000, 64_000, 512_000)
PRIMARY = 64_000
BUDGET_S = 0.6
ARMS = ("abstain", "fixed", "cheap_first", "receipt_rank", "receipt_no_reuse_gate")


def saving(receipt, index=None, *, configs=(INCUMBENT, CHALLENGER)):
    pairs = defaultdict(dict)
    for r in receipt["samples"]:
        key = tuple(r["config"])
        if not r["correct"] or key in pairs[r["pair"]]:
            raise ValueError("incorrect or duplicate paired timing")
        pairs[r["pair"]][key] = r["us"]
    incumbent, challenger = configs
    if not pairs or any(set(p) != {incumbent, challenger} for p in pairs.values()):
        raise ValueError("incomplete direct pair")
    ds = sorted(p[incumbent] - p[challenger] for p in pairs.values())
    return stats.median(ds) if index is None else ds[index]


def measure(binary, n, seed, *, configs=(INCUMBENT, CHALLENGER)):
    with Resident(binary) as worker:
        a = campaign(worker.sample, *configs, n, 1, seed)
        b = campaign(worker.sample, *configs, n, 1, seed + 100_000)
        short = {"wall_s": a["wall_s"] + b["wall_s"], "warm_pair_s": b["wall_s"],
                 "samples": a["samples"] + [{**s, "pair": 1} for s in b["samples"]]}
        full = campaign(worker.sample, *configs, n, FULL, seed + 200_000)
    return {"short": short, "full": full}


def forecast(cal, n):
    neighbors = sorted(cal, key=lambda k: (abs(n - k), k))[:2]
    rows = [row for k in neighbors for row in cal[k]]
    return {"size": n, "neighbors": neighbors,
            "gain_us": stats.median(saving(r["full"]) for r in rows),
            "short_reserve_s": 1.25 * max(r["short"]["wall_s"] for r in rows),
            "full_reserve_s": 1.25 * max(r["full"]["wall_s"] for r in rows)}


def replay(plans, receipts, arm, reuse, budget=BUDGET_S, *, timing_saving=saving, priority=None,
           stop_if_nonpositive=False):
    fees = 0.0
    decisions = []
    def cost(p):
        return p["short_reserve_s"] + p["full_reserve_s"]

    def value(p):
        return reuse * p["gain_us"] / 1e6 - cost(p)

    if arm == "fixed":
        ordered = sorted(plans, key=lambda p: p["size"])
    elif arm == "cheap_first":
        ordered = sorted(plans, key=lambda p: (cost(p), p["size"]))
    else:
        ordered = sorted(plans, key=lambda p: (-value(p) / cost(p), p["size"]))
    ordered = list(ordered)
    while ordered:
        if priority is not None:
            ordered.sort(key=lambda p: (-priority(p, budget - fees), p["size"]))
            if stop_if_nonpositive and priority(ordered[0], budget - fees) <= 0:
                for p in ordered:
                    decisions.append({
                        "size": p["size"], "bought": False, "confirmed": False,
                        "switched": False, "short_s": 0.0, "full_s": 0.0,
                        "reason": "policy_stop", "cumulative_s": fees,
                        "overrun_s": max(0.0, fees - budget),
                    })
                break
        p = ordered.pop(0)
        n = p["size"]
        row = {"size": n, "bought": False, "confirmed": False, "switched": False,
               "short_s": 0.0, "full_s": 0.0}
        if arm == "abstain":
            row["reason"] = "abstain"
        elif arm != "receipt_no_reuse_gate" and value(p) <= 0:
            row["reason"] = "preprobe_reuse"
        elif fees + cost(p) > budget:
            row["reason"] = "short_reservation"
        else:
            short = receipts[n]["short"]
            row.update(bought=True, short_s=short["wall_s"], reason="short_reject")
            fees += short["wall_s"]
            reserve = max(p["full_reserve_s"], FULL * short["warm_pair_s"])
            if timing_saving(short, 0) * reuse / 1e6 > short["wall_s"] + reserve:
                if fees + reserve > budget:
                    row["reason"] = "full_reservation"
                else:
                    full = receipts[n]["full"]
                    fees += full["wall_s"]
                    switch = fees <= budget and timing_saving(full, 2) * reuse / 1e6 > (
                        short["wall_s"] + full["wall_s"])
                    row.update(confirmed=True, full_s=full["wall_s"], switched=switch,
                               reason="switch" if switch else "full_reject")
        row["cumulative_s"] = fees
        row["overrun_s"] = max(0.0, fees - budget)
        decisions.append(row)
    return decisions


def summarize(rows):
    summary = {}
    for h in HORIZONS:
        selected = {a: [r for r in rows if r["arm"] == a and r["reuse"] == h] for a in ARMS}
        summary[h] = {}
        for arm, cells in selected.items():
            summary[h][arm] = {
                **{k: sum(r[k] for r in cells) for k in ("bought", "confirmed", "switched", "unpaid_switch")},
                "mean_ms": 1e3 * stats.mean(r["net_s"] for r in cells),
                "mean_short_s_per_queue": sum(r["short_s"] for r in cells) / len(SEEDS),
                "mean_full_s_per_queue": sum(r["full_s"] for r in cells) / len(SEEDS),
                "max_queue_spend_s": max(r["cumulative_s"] for r in cells),
                "max_overrun_s": max(r["overrun_s"] for r in cells),
                "preprobe_reuse": sum(r["reason"] == "preprobe_reuse" for r in cells),
                "paying": sum(r["paying"] for r in cells),
                "budget_missed_paying": sum(r["paying"] and r["reason"] in
                                          ("short_reservation", "full_reservation") for r in cells),
            }
        if h == PRIMARY:
            contrasts = {}
            for arm in ("abstain", "fixed", "cheap_first"):
                ds = [1000 * (stats.mean(r["net_s"] for r in selected["receipt_rank"] if r["size"] == n)
                              - stats.mean(r["net_s"] for r in selected[arm] if r["size"] == n)) for n in TEST]
                rng = random.Random(31700)
                draws = [stats.mean(rng.choices(ds, k=len(ds))) for _ in range(20_000)]
                contrasts[arm] = {"mean_ms": stats.mean(ds), "descriptive_shape_bootstrap95_ms": interval(draws)}
            summary[h]["receipt_minus"] = contrasts
    return summary


def run(out, arch):
    if set(CAL) & set(TEST):
        raise ValueError("calibration/test overlap")
    out.mkdir(parents=True, exist_ok=False)
    source = ROOT / "examples/performance_evolution/transpose_probe.cu"
    binary = out.resolve() / "transpose"
    cmd = ["nvcc", "-O3", f"-arch={arch}", str(source), "-o", str(binary)]
    subprocess.run(cmd, check=True, timeout=90)
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,pci.bus_id", "--format=csv,noheader"], text=True
    ).strip()
    _write_json(out / "protocol.json", {
        "schema": "routeinfra.cuda-wall-budget-transfer.v1", "gpu": gpu, "compile": cmd,
        "source_sha256": sha256_file(source), "binary_sha256": sha256_file(binary),
        "runner_sha256": sha256_file(Path(__file__)), "incumbent": INCUMBENT, "challenger": CHALLENGER,
        "calibration": CAL, "test_sizes": TEST, "seeds": SEEDS, "horizons": HORIZONS, "primary": PRIMARY,
        "budget_s_per_seed_horizon": BUDGET_S, "arms": ARMS, "short_pairs": 2, "full_pairs": FULL,
        "scope": "resident marginal wall, including setup and correctness; no worker startup or calibration fee",
        "reservation": "nearest two sizes; reserve 1.25 x observed max per stage; before full also use 12 x warm short-pair time",
        "ranking": "predicted net divided by total reserve; same reuse screen for fixed, cheap and receipt",
        "overrun": "actual debit, no further purchases if exhausted; no switch on full-stage overrun",
    })
    print("Frozen transpose split and common wall budget; acquiring calibration.", flush=True)
    cal = {n: [measure(binary, n, n + s + 70000) for s in SEEDS] for n in CAL}
    _write_json(out / "calibration.json", cal)
    plans = [forecast(cal, n) for n in TEST]
    _write_json(out / "frozen_plans.json", plans)
    print("Pre-probe predictions frozen; collecting shared audit measurements.", flush=True)
    jobs = [(n, s) for n in TEST for s in SEEDS]
    random.Random(31700).shuffle(jobs)
    receipts = {(n, s): measure(binary, n, n + s) for n, s in jobs}
    _write_json(out / "receipts.json", [{"size": n, "seed": s, **r} for (n, s), r in receipts.items()])
    decisions = [{**r, "seed": s, "reuse": h, "arm": a}
                 for s in SEEDS for h in HORIZONS for a in ARMS
                 for r in replay(plans, {n: receipts[n, s] for n in TEST}, a, h)]
    _write_json(out / "frozen_decisions.json", decisions)
    print("Decisions frozen; collecting independent holdout in fresh workers.", flush=True)
    random.Random(31702).shuffle(jobs)
    held = {}
    for n, s in jobs:
        with Resident(binary) as worker:
            held[n, s] = campaign(worker.sample, INCUMBENT, CHALLENGER, n, FULL, n + s + 900_000)
    _write_json(out / "holdout.json", [{"size": n, "seed": s, **r} for (n, s), r in held.items()])
    rows = []
    for r in decisions:
        key = r["size"], r["seed"]
        gross = saving(held[key]) * r["reuse"] / 1e6
        paid = r["short_s"] + r["full_s"]
        fee = sum(receipts[key][stage]["wall_s"] for stage in ("short", "full"))
        rows.append({**r, "net_s": (gross if r["switched"] else 0.0) - paid,
                     "unpaid_switch": r["switched"] and gross <= paid, "paying": gross > fee})
    _write_json(out / "audit.json", rows)
    _write_json(out / "summary.json", summarize(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arch", default="sm_120")
    args = parser.parse_args()
    run(args.output, args.arch)
