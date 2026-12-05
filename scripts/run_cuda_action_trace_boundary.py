#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Freeze and measure the action-space gate before buying LLM decisions."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

import run_cuda_action_feedback_trace as flash


# Each index is an entire sibling family, never split across stages.
FAMILIES = (
    ((72, 104, 136, 168), 384),
    ((76, 108, 140, 172), 384),
    ((84, 116, 148, 180), 512),
    ((92, 124, 156, 188), 7),
)
PATTERNS = ("clustered", "spread")
SEEDS = (9017, 9041, 9067)
MIN_RELATIVE_MARGIN = 0.02


def sequence(family, pattern):
    shapes, count = FAMILIES[family]
    if pattern == "clustered":
        return tuple(shape for shape in shapes for _ in range(count))
    if pattern == "spread":
        return shapes * count
    raise ValueError(pattern)


def expected_paths(values, action):
    residency = flash.Residency(action)
    return dict(Counter(residency.step(i, s)[0] for i, s in enumerate(values)))


def worker(family, seed, order):
    results = []
    for pattern, action in order:
        values = sequence(family, pattern)
        start = time.perf_counter()
        row = flash.worker(family, pattern, seed, action, sequence=values)
        row["evaluation_wall_s"] = time.perf_counter() - start
        row["expected_paths"] = expected_paths(values, action)
        row["path_contract_ok"] = row["counts"] == row["expected_paths"]
        results.append(row)
    return results


def audit_family(rows):
    index = {(r["pattern"], r["seed"], r["action"]): r for r in rows}
    result = {}
    for action in ("early", "late"):
        cells = {}
        for pattern in PATTERNS:
            deltas = []
            relative = []
            eligible = []
            for seed in SEEDS:
                parent = index[pattern, seed, "eager"]
                child = index[pattern, seed, action]
                delta = parent["service_s"] - child["service_s"]
                deltas.append(delta)
                relative.append(delta / parent["service_s"])
                eligible.append(
                    all(flash.gate(r) and r["path_contract_ok"]
                        for r in (parent, child))
                    and child["counts"].get("replay", 0) > 0
                )
            cells[pattern] = {
                "paired_delta_s": deltas,
                "median_delta_s": statistics.median(deltas),
                "relative_delta": relative,
                "eligible": eligible,
                "stable_win": all(
                    ok and value >= MIN_RELATIVE_MARGIN
                    for ok, value in zip(eligible, relative, strict=True)
                ),
            }
        result[action] = cells
    return result


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    scoring = Path(flash._reference.__code__.co_filename)
    sources = [Path(__file__), Path(flash.__file__), scoring]
    flash._write_json(out / "protocol.json", {
        "families": FAMILIES, "calibration": [0], "held_out": [1, 2, 3],
        "patterns": PATTERNS, "seeds": SEEDS, "actions": flash.ACTIONS,
        "operator": "FP16 causal Flash SDPA, no backend fallback",
        "arrival_slot_s": flash.ARRIVAL_S, "ttl_slots": flash.TTL_SLOTS,
        "p99_proxy_slo_s": flash.P99_SLO_S,
        "peak_extra_allocated_bytes_limit": flash.EXTRA_PEAK_BYTES,
        "minimum_relative_margin_each_repeat": MIN_RELATIVE_MARGIN,
        "advance_rule": "same action wins every clustered repeat in at least two "
                        "held-out families, with no replay in their spread siblings",
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sources},
    })
    audits = {}
    for family in range(len(FAMILIES)):
        rows = []
        for seed in SEEDS:
            order = [(p, a) for p in PATTERNS for a in flash.ACTIONS]
            random.Random(seed + family * 1009).shuffle(order)
            start = time.perf_counter()
            proc = subprocess.run(
                [sys.executable, __file__, "--worker", str(family), str(seed),
                 json.dumps(order)],
                capture_output=True, text=True, timeout=180, check=False,
            )
            receipt = {"family": family, "seed": seed, "order": order,
                       "process_wall_s": time.perf_counter() - start}
            path = out / f"family-{family}-seed-{seed}.json"
            if proc.returncode:
                flash._write_json(path, {**receipt, "error": proc.stderr[-4000:]})
                raise RuntimeError(f"worker failed; see {path}")
            batch = json.loads(proc.stdout)
            flash._write_json(path, {**receipt, "rows": batch})
            rows.extend(batch)
        audits[family] = audit_family(rows)
        print(f"completed family {family}", flush=True)
    supported = {
        a: [i for i in range(1, len(FAMILIES))
            if audits[i][a]["clustered"]["stable_win"]
            and not any(audits[i][a]["spread"]["eligible"])]
        for a in ("early", "late")
    }
    flash._write_json(out / "summary.json", {
        "advance": any(len(f) >= 2 for f in supported.values()),
        "llm_calls": 0, "supported_families_by_action": supported,
        "families": audits,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", nargs=3)
    args = parser.parse_args()
    if args.worker:
        family, seed, order = args.worker
        print(json.dumps(worker(int(family), int(seed), json.loads(order))))
    elif args.output:
        run(args.output)
    else:
        parser.error("--output is required")
