#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Attribute process-level HiCache timing contrasts without changing the scoring gate."""

import argparse
from itertools import combinations
import json
from pathlib import Path
from statistics import median

from run_sglang_cutover_cost import RESUME_SLO_MS, WORKFLOW_SLO_MS, dump, generate, server
from run_sglang_event_and_dose import DOSES, HOLDOUT_LENGTHS, POOLS, ROUNDS, collect_b, signature
from run_sglang_readback_dose import WAIT_NS

PARTS = ("prime", "pressure", "resume", "tool_wait", "client_gap")
ROLES = ("prime", "target", "contender", "short_background", "long_background")


def wall_parts(row):
    spans = []
    totals = dict.fromkeys(PARTS, 0)
    if len(row["resumes"]) != ROUNDS or len(row["phases"]) != 3 * ROUNDS:
        raise ValueError("incomplete workflow")
    for i in range(len(row["resumes"])):
        phases = [row["phases"][f"{i}/{j}"] for j in range(3)]
        resume = row["resumes"][str(i)]
        for kind, request in zip(("prime", "pressure", "pressure", "resume"), (*phases, resume)):
            totals[kind] += request["completed_ns"] - request["submitted_ns"]
        last = max(p["completed_ns"] for p in phases)
        wait = max(0, phases[0]["completed_ns"] + WAIT_NS - last)
        if resume["submitted_ns"] < last + wait:
            raise ValueError("resume submitted before phases/tool were complete")
        totals["tool_wait"] += wait
        for request in (*phases, resume):
            spans.append((request["submitted_ns"], request["completed_ns"]))
    ordered = sorted(spans)
    if any(s > e for s, e in ordered) or any(e > s for (_, e), (s, _) in zip(ordered, ordered[1:])):
        raise ValueError("expected nonoverlapping requests with valid timestamps")
    totals["client_gap"] = round(row["workflow_ms"] * 1e6) - sum(totals.values())
    if totals["client_gap"] < 0 or ordered[-1][1] - ordered[0][0] > round(row["workflow_ms"] * 1e6):
        raise ValueError("request spans must fit the workflow")
    return {part: value / 1e6 for part, value in totals.items()}


def difference(left, right):
    return {part: left[part] - right[part] for part in PARTS}


def additive_median(rows):
    ordered = sorted(rows, key=lambda p: sum(p.values()))
    n = len(ordered)
    middle = ordered[(n - 1) // 2:n // 2 + 1]
    return {part: median(p[part] for p in middle) for part in PARTS}


def profile_b(directory):
    processes = {}
    for file in sorted(directory.glob("plain-*-*-*/workflows.json")):
        _, block, period, pool = file.parent.name.split("-")
        processes[file.parent.name] = (int(block), int(period), int(pool), json.loads(file.read_text()))
    blocks = {b for b, _, _, _ in processes.values()}
    if not blocks or any(sorted((i, s) for b, i, s, _ in processes.values() if b == block)
                         not in (list(enumerate(POOLS)), list(enumerate(8192 if s == 4096 else 4096 for s in POOLS)))
                         for block in blocks):
        raise ValueError("expected complete, balanced process blocks")
    keys = set(next(iter(processes.values()))[3])
    if any(set(rows) != keys for _, _, _, rows in processes.values()):
        raise ValueError("incomplete or unmatched process cells")
    cells = sorted({tuple(map(int, rid.split("-")[:2])) for rid in keys})
    result = {}
    for length in sorted({size for size, _ in cells}):
        trials = [trial for size, trial in cells if size == length]
        medians = {}
        for name, (_, _, pool, rows) in processes.items():
            deltas = []
            for trial in trials:
                parts = [wall_parts(rows[f"{length}-{trial}-{dose}"]) for dose in DOSES]
                deltas.append(difference(parts[1], parts[0]))
            medians[name] = {"pool": pool, "parts_ms": additive_median(deltas)}
        nulls = []
        for (a, left), (b, right) in combinations(medians.items(), 2):
            if left["pool"] == right["pool"]:
                parts = difference(left["parts_ms"], right["parts_ms"])
                nulls.append(dict(left=a, right=b, total_ms=sum(parts.values()), parts_ms=parts))
        per_trial = [[rows[f"{length}-{trial}-{d}"]
                      for _, _, _, rows in processes.values() for d in DOSES] for trial in trials]
        effects = []
        for block in sorted(blocks):
            names = sorted(name for name, (b, _, _, _) in processes.items() if b == block)
            if len(names) != 4:
                raise ValueError("unexpected number of process periods")
            for a, b in (names[:2], names[2:]):
                small, large = sorted((a, b), key=lambda name: medians[name]["pool"])
                parts = difference(medians[small]["parts_ms"], medians[large]["parts_ms"])
                effects.append(dict(small=small, large=large, total_ms=sum(parts.values()), parts_ms=parts))
        result[length] = dict(trials_per_process=len(trials),
                              workflow_count=sum(map(len, per_trial)),
                              parity=all(len({signature(r) for r in sample}) == 1 for sample in per_trial),
                              slo=all(r["workflow_ms"] <= ROUNDS * WORKFLOW_SLO_MS
                                      and all(0 <= v["resume_ms"] <= RESUME_SLO_MS for v in r["resumes"].values())
                                      for sample in per_trial for r in sample),
                              process_dose_medians=medians, cross_pool_contrasts=effects,
                              same_pool_contrasts=sorted(nulls, key=lambda c: -abs(c["total_ms"])))
    return result


def compare_a(rows):
    pairs = []
    for key, left in rows.items():
        if not key.endswith("-0"):
            continue
        right = rows.get(key[:-1] + "10", {})
        a, b = left.get("signature"), right.get("signature")
        complete = a is not None and b is not None and len(a) == len(b) == len(ROLES)
        changed = [role for role, x, y in zip(ROLES, a, b, strict=True) if x != y] if complete else None
        pairs.append(dict(pair=key[:-2], valid=bool(left.get("valid") and right.get("valid")),
                          changed=changed))
    return sorted(pairs, key=lambda p: p["pair"])


def collect_recheck(args):
    args.model = args.model.resolve(strict=True)
    args.b.mkdir(parents=True)
    dump(args.b / "protocol.json", dict(order=POOLS, lengths=HOLDOUT_LENGTHS, trials=2,
         profiler=False, scope="independent diagnostic replication on same lengths; no promotion",
         model=str(args.model)))
    for i, slots in enumerate(POOLS):
        out = args.b / f"plain-0-{i}-{slots}"
        print(f"Unprofiled diagnostic process {i}: {slots} slots", flush=True)
        with server(args, out, slots):
            generate(args.port, 16000, 128, 8)
            collect_b(args.port, out, period=i, trials=2, lengths=HOLDOUT_LENGTHS)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--b", required=True, type=Path)
    p.add_argument("--a", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--model", type=Path, help="collect a fresh four-process run under --b before audit")
    p.add_argument("--port", type=int, default=18891)
    args = p.parse_args()
    if args.model:
        collect_recheck(args)
    dump(args.out, {"b": profile_b(args.b), "a": compare_a(json.loads(args.a.read_text())),
                    "rounds": ROUNDS})


if __name__ == "__main__":
    main()
