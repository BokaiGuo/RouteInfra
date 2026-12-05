#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Replay frozen discovery policies on disjoint transpose queues at common spend limits."""
import argparse
import json
from pathlib import Path
import random
import statistics as stats
import subprocess

from run_cuda_wall_budget_transfer import (
    ARMS, CAL, CHALLENGER, FULL, INCUMBENT, ROOT, TEST, Resident, _write_json,
    campaign, forecast, measure, replay, saving, sha256_file,
)
from audit_cuda_switch_support_shift import interval

ARCHIVE = ROOT / "benchmark_results/cuda-wall-budget-transfer-20261204"
QUEUES = tuple(tuple(283 + 56 * (q + 8 * block) for block in range(4)) for q in range(8))
SEEDS = (39103, 39107, 39113)
CAP = 0.8
CHECKPOINTS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, CAP)
PRIMARY = 0.4
HORIZONS = (96_000, 128_000, 160_000, 192_000, 256_000, 384_000, 512_000)


def reserve(plan):
    return plan["short_reserve_s"] + plan["full_reserve_s"]


def calibrate(cal):
    """Nearest achievable half-admission, breaking ties toward lower reuse."""
    loo = [forecast({k: v for k, v in cal.items() if k != n}, n) for n in cal]
    feasible = [p for p in loo if reserve(p) <= CAP]
    counts = {h: sum(h * p["gain_us"] / 1e6 > reserve(p) for p in feasible) for h in HORIZONS}
    mixed = [h for h, n in counts.items() if 0 < n < len(feasible)]
    if not mixed:
        raise ValueError("calibration has no mixed-admission horizon")
    h = min(mixed, key=lambda h: (abs(2 * counts[h] - len(feasible)), h))
    return h, {"eligible": len(feasible), "passed": counts, "leave_one_out": loo}


def snapshot(trace, gross, limit):
    """Completed-stage prefix, charging a short even if its confirmation is pending."""
    paid = gained = 0.0
    shorts = fulls = switches = 0
    pending = None
    for row in trace:
        if not row["bought"]:
            continue
        for stage, completed in (("short", True), ("full", row["confirmed"])):
            if not completed:
                break
            if paid + row[f"{stage}_s"] > limit + 1e-12:
                pending = {"size": row["size"], "stage": stage}
                break
            paid += row[f"{stage}_s"]
            if stage == "short":
                shorts += 1
            else:
                fulls += 1
                if row["switched"]:
                    switches += 1
                    gained += gross[row["size"]]
        if pending is not None:
            break
    return {"spent_s": paid, "unused_s": max(0.0, limit - paid), "gross_s": gained,
            "net_s": gained - paid, "shorts": shorts, "fulls": fulls, "switches": switches,
            "pending": pending}


def summarize(rows):
    result = {}
    for limit in CHECKPOINTS:
        cells = [r for r in rows if r["limit_s"] == limit]
        means = {
            arm: {k: stats.mean(r[k] for r in cells if r["arm"] == arm)
                  for k in ("spent_s", "unused_s", "gross_s", "net_s", "shorts", "fulls", "switches")}
            for arm in ARMS
        }
        contrasts = {}
        for arm in ("fixed", "cheap_first", "abstain"):
            def queue_delta(q, metric):
                return 1000 * (
                    stats.mean(r[metric] for r in cells if r["queue"] == q and r["arm"] == "receipt_rank")
                    - stats.mean(r[metric] for r in cells if r["queue"] == q and r["arm"] == arm)
                )
            ds = [queue_delta(q, "net_s") for q in range(len(QUEUES))]
            rng = random.Random(39100)
            draws = [stats.mean(rng.choices(ds, k=len(ds))) for _ in range(20_000)]
            contrasts[arm] = {"mean_net_ms": stats.mean(ds), "paired_queue_net_ms": ds,
                              "descriptive_bootstrap95_ms": interval(draws),
                              "mean_spend_ms": stats.mean(queue_delta(q, "spent_s") for q in range(len(QUEUES)))}
        result[limit] = {"means_per_queue": means, "receipt_minus": contrasts}
    return result


def run(out):
    sizes = [n for queue in QUEUES for n in queue]
    if len(set(sizes)) != len(sizes) or set(sizes) & (set(CAL) | set(TEST)):
        raise ValueError("queue overlap or previously measured size")
    source = ROOT / "examples/performance_evolution/transpose_probe.cu"
    binary = ARCHIVE / "transpose"
    cal_file = ARCHIVE / "calibration.json"
    parent = json.loads((ARCHIVE / "protocol.json").read_text())
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,pci.bus_id", "--format=csv,noheader"], text=True
    ).strip()
    if (gpu != parent["gpu"] or sha256_file(source) != parent["source_sha256"]
            or sha256_file(binary) != parent["binary_sha256"]):
        raise ValueError("archived calibration identity mismatch")
    cal = {int(n): v for n, v in json.loads(cal_file.read_text()).items()}
    if set(cal) != set(CAL):
        raise ValueError("unexpected archived calibration split")
    h, calibration = calibrate(cal)
    plans = {n: forecast(cal, n) for n in sizes}
    out.mkdir(parents=True, exist_ok=False)
    _write_json(out / "protocol.json", {
        "schema": "routeinfra.cuda-spend-frontier.v1", "gpu": gpu,
        "calibration_sha256": sha256_file(cal_file), "parent_protocol_sha256": sha256_file(ARCHIVE / "protocol.json"),
        "binary_sha256": sha256_file(binary), "runner_sha256": sha256_file(Path(__file__)),
        "policy_sha256": sha256_file(Path(replay.__code__.co_filename)),
        "sizes_by_queue": QUEUES, "seeds": SEEDS, "primary_reuse": h,
        "horizon_calibration": calibration, "cap_s": CAP, "checkpoints_s": CHECKPOINTS,
        "primary_limit_s": PRIMARY, "arms": ARMS, "short_pairs": 2, "full_pairs": FULL,
        "metric": "net per queue at a common completed-stage spend limit; idle slack uncharged",
        "scope": "resident marginal CUDA campaign wall; excludes process startup and offline audit/calibration",
    })
    _write_json(out / "frozen_plans.json", plans)
    print(f"Frozen {len(QUEUES)} queues, reuse {h:,}; measuring shared CUDA probe/confirm receipts.", flush=True)
    jobs = [(n, seed) for n in sizes for seed in SEEDS]
    random.Random(39100).shuffle(jobs)
    receipts = {(n, seed): measure(binary, n, n + seed) for n, seed in jobs}
    _write_json(out / "receipts.json", [{"size": n, "seed": seed, **r} for (n, seed), r in receipts.items()])
    traces = [{"queue": q, "seed": seed, "arm": arm, "trace": replay(
        [plans[n] for n in queue], {n: receipts[n, seed] for n in queue}, arm, h, CAP)}
        for q, queue in enumerate(QUEUES) for seed in SEEDS for arm in ARMS]
    _write_json(out / "frozen_traces.json", traces)
    print("Trace decisions frozen; measuring independent deployment latency.", flush=True)
    random.Random(39101).shuffle(jobs)
    held = {}
    for n, seed in jobs:
        with Resident(binary) as worker:
            held[n, seed] = campaign(worker.sample, INCUMBENT, CHALLENGER, n, FULL, n + seed + 900_000)
    _write_json(out / "holdout.json", [{"size": n, "seed": seed, **r} for (n, seed), r in held.items()])
    rows = [{"queue": t["queue"], "seed": t["seed"], "arm": t["arm"], "limit_s": limit,
             **snapshot(t["trace"], {
                 n: saving(held[n, t["seed"]]) * h / 1e6 for n in QUEUES[t["queue"]]
             }, limit)} for t in traces for limit in CHECKPOINTS]
    _write_json(out / "audit.json", rows)
    _write_json(out / "summary.json", summarize(rows))
    print(f"Completed {len(jobs) * (2 + 2 * FULL) * 2:,} paired-config timing samples.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
