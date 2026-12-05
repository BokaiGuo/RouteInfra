#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Budgeted discovery outside row-max calibration support."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import statistics as stats
import subprocess
import time

from audit_cuda_switch_support_coverage import paired_saving_us
from run_cuda_feedback_presentation import ROOT, _write_json, sha256_file
from run_cuda_resident_probe import Resident, campaign
from run_cuda_switch_support_shift import CALIBRATION_SIZES, LEAD, RIVAL, loo_support_radius

NEAR_ANCHOR = (2095, 2099, 2101, 2109, 2113, 2117, 2121, 2123, 2125, 2127, 2129, 2133)
DISTANT = (3359, 3389, 3421, 3451, 3511, 3541, 3591, 3631, 3711, 3791, 3871, 3951)
SIZES = NEAR_ANCHOR + DISTANT
ANCHOR = 2111
SLOTS = 6
SEEDS = (31601, 31607, 31613, 31619, 31627)
HORIZONS = (128_000, 256_000, 512_000, 1_024_000)
PRIMARY_HORIZON = 512_000
SHORT, FULL = 2, 12


def allocation(sizes):
    ordered = sorted(sizes)
    if len(set(ordered)) != len(ordered) or len(ordered) % SLOTS:
        raise ValueError("need unique shapes and equal fixed strata")
    return {
        "abstain": [],
        "fixed": ordered[::len(ordered) // SLOTS],
        "receipt_local": sorted(ordered, key=lambda n: (abs(n - ANCHOR), n))[:SLOTS],
    }


def paired_deltas(samples):
    # Reuse the existing strict pair validation, then retain the individual deltas.
    paired_saving_us(samples)
    pairs = {}
    for row in samples:
        pairs.setdefault(row["pair"], {})[tuple(row["config"])] = row["us"]
    return sorted(p[LEAD] - p[RIVAL] for p in pairs.values())


def should_confirm(short, reuse):
    estimate = short["warm_pair_s"] * FULL
    return min(paired_deltas(short["samples"])) * reuse / 1e6 > short["wall_s"] + estimate


def should_switch(short, full, reuse):
    # Conservative order statistic, not a confidence guarantee under correlated timings.
    floor = paired_deltas(full["samples"])[2]
    return floor * reuse / 1e6 > short["wall_s"] + full["wall_s"]


def score(bought, escalate, switch, short, full, held, reuse):
    gross = paired_saving_us(held["samples"]) * reuse / 1e6
    acquisition = short["wall_s"] if bought else 0.0
    confirmation = full["wall_s"] if escalate else 0.0
    return {
        "bought": bought, "confirmed": escalate, "switched": switch,
        "short_s": acquisition, "full_s": confirmation,
        "net_s": (gross if switch else 0.0) - acquisition - confirmation,
        "slower_switch": switch and gross < 0,
        "unpaid_switch": switch and gross <= acquisition + confirmation,
        "paying_headroom": gross > short["wall_s"] + full["wall_s"],
        "held_gross_s": gross,
    }


def run(out, arch, previous):
    prior = json.loads((previous / "protocol.json").read_text())
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,pci.bus_id", "--format=csv,noheader"], text=True
    ).strip()
    source = ROOT / "examples/performance_evolution/row_sum_probe.cu"
    if (gpu, sha256_file(source)) != (prior["gpu"], prior["source_sha256"]):
        raise ValueError("previous evidence and this GPU/source do not match")
    old = {ANCHOR}
    for path in (ROOT / "benchmark_results").glob("cuda-*/protocol.json"):
        protocol = json.loads(path.read_text())
        if protocol.get("schema") == "routeinfra.cuda-budgeted-discovery.v1":
            continue  # An explicit repeat of this protocol on the same frozen grid.
        for key in ("sizes", "test_sizes", "targets", "calibration", "target_sizes", "holdout"):
            values = protocol.get(key)
            if isinstance(values, list):
                old.update(v for v in values if type(v) is int)
    radius, _ = loo_support_radius(CALIBRATION_SIZES)
    if old.intersection(SIZES) or any(min(abs(n - k) for k in CALIBRATION_SIZES) <= radius for n in SIZES):
        raise ValueError("test sizes overlap archived protocols or calibration support")
    arms = allocation(SIZES)
    out.mkdir(parents=True, exist_ok=False)
    binary = out.resolve() / "row_max"
    command = ["nvcc", "-O3", f"-arch={arch}", "-DROUTEINFRA_ROW_MAX", str(source), "-o", str(binary)]
    subprocess.run(command, check=True, timeout=90)
    _write_json(out / "protocol.json", {
        "schema": "routeinfra.cuda-budgeted-discovery.v1",
        "gpu": gpu, "source_sha256": sha256_file(source), "binary_sha256": sha256_file(binary),
        "runner_sha256": sha256_file(Path(__file__)), "compile": command,
        "test_sizes": SIZES, "historical_anchor": ANCHOR, "prior_protocol_sha256": sha256_file(previous / "protocol.json"),
        "near_anchor": NEAR_ANCHOR, "distant": DISTANT, "seeds": SEEDS, "horizons": HORIZONS,
        "primary_horizon": PRIMARY_HORIZON, "support_radius": radius, "arms": arms, "slots": SLOTS,
        "incumbent": LEAD, "rival": RIVAL, "short_pairs": SHORT, "full_pairs": FULL,
        "confirmation_worker": "same workspace as short; costs include short's workspace setup but exclude process startup",
        "escalate": "min paired saving * reuse > short wall + 12 * second-pair wall",
        "switch": "third smallest full paired saving * reuse > measured short + full wall",
        "audit": "physically sample every state; charge only the stages requested by each policy; untouched median paired savings",
    })
    print("Frozen allocations; measuring direct short and warm confirmations.", flush=True)
    order = [(n, s) for n in SIZES for s in SEEDS]
    random.Random(31600).shuffle(order)
    receipts = {}
    decisions = []
    for size, seed in order:
        with Resident(binary) as worker:
            first = campaign(worker.sample, LEAD, RIVAL, size, 1, size + seed)
            second = campaign(worker.sample, LEAD, RIVAL, size, 1, size + seed + 20_000)
            short = {"wall_s": first["wall_s"] + second["wall_s"], "warm_pair_s": second["wall_s"],
                     "samples": first["samples"] + [{**s, "pair": 1} for s in second["samples"]]}
            escalations = {h: should_confirm(short, h) for h in HORIZONS}
            full = campaign(worker.sample, LEAD, RIVAL, size, FULL, size + seed + 40_000)
        receipts[size, seed] = short, full
        for h in HORIZONS:
            escalate = escalations[h]
            switch = escalate and should_switch(short, full, h)
            for arm, selected in arms.items():
                bought = size in selected
                decisions.append({"size": size, "seed": seed, "reuse": h, "arm": arm, "bought": bought,
                                  "escalate": bought and escalate, "switch": bought and switch})
    _write_json(out / "discovery_receipts.json", [{"size": n, "seed": s, "short": a, "full": b}
                for (n, s), (a, b) in receipts.items()])
    _write_json(out / "frozen_decisions.json", decisions)
    print("Switch decisions frozen; measuring independent held-out timing.", flush=True)
    random.Random(31602).shuffle(order)
    held = {}
    for size, seed in order:
        with Resident(binary) as worker:
            held[size, seed] = campaign(worker.sample, LEAD, RIVAL, size, FULL, size + seed + 60_000)
    _write_json(out / "holdout.json", [{"size": n, "seed": s, **r} for (n, s), r in held.items()])
    audit = []
    for row in decisions:
        key = row["size"], row["seed"]
        audit.append({**row, **score(row["bought"], row["escalate"], row["switch"],
                                    *receipts[key], held[key], row["reuse"])})
    _write_json(out / "audit.json", audit)
    print(f"Audited {len(audit)} replays; all timings passed worker correctness checks.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--arch", default="sm_120")
    args = parser.parse_args()
    run(args.output, args.arch, args.previous)
