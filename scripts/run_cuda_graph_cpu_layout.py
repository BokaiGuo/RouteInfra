#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Test whether split CPU affinity makes the eager/eager Graph gate resolvable."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

import run_cuda_graph_balanced_residency as balanced
import run_cuda_graph_paced_residency as paced


FAMILIES = ((168, 216, 600, 6200), (304, 352, 2400, 6200),
            (456, 544, 1800, 5800), (256, 328, 850, 6200), (480, 576, 1100, 6250))
SHAM_FAMILIES = (0, 1, 2)
GRAPH_FAMILIES = (3, 4)
COUNT = 6400
SEED = 3389
LIMIT_S = 0.005


def cpu_layout(allowed, root=Path("/sys/devices/system/cpu")):
    groups = {}
    for cpu in sorted(allowed):
        topology = root / f"cpu{cpu}" / "topology"
        package = (topology / "physical_package_id").read_text().strip()
        siblings = (topology / "thread_siblings_list").read_text().strip()
        groups.setdefault(package, {}).setdefault(siblings, cpu)
    for cores in groups.values():
        ids = list(cores.values())
        if len(ids) >= 2:
            return tuple(ids[1:3] if len(ids) >= 3 else ids)
    raise ValueError("need two distinct physical cores in one package")


def workloads(family):
    a, b, short, long = FAMILIES[family]
    return {p: ((a,) * hits + (b, a) * (COUNT - hits) + (b,) * hits, hits)
            for p, hits in zip(balanced.PATTERNS, (short, long), strict=True)}


def plan(family, phase):
    if phase == "graph":
        return [(p, "split", o) for p in balanced.PATTERNS for o in balanced.ORIENTATIONS]
    contexts = [("short", "ABBA"), ("long", "BAAB")]
    if family % 2:
        contexts.reverse()
    return [(p, layout, o) for i, (p, o) in enumerate(contexts)
            for layout in (("default", "split") if (family + i) % 2 == 0
                           else ("split", "default"))]


def measure(family, phase, affinity):
    specs = plan(family, phase)
    order = [(p, "lease" if phase == "graph" and label == "B" else "eager", False,
              affinity if placement == "split" else None)
             for p, placement, o in specs for label in o]
    result = paced.worker(family, SEED + family, shapes=FAMILIES[family][:2],
                          workloads=workloads(family), order=order)
    result["blocks"] = []
    for i, (pattern, layout, orientation) in enumerate(specs):
        cells = result["cells"][4 * i:4 * i + 4]
        block = balanced.block_result((pattern, "effect" if phase == "graph" else "sham",
                                       orientation), cells)
        block["layout"] = layout
        block["windows"] = [{k: w[k] for k in (
            "service_s", "p99_from_due_s", "p99_submit_lag_s", "additional_allocated_bytes",
            "correctness_checks")} for w in cells]
        result["blocks"].append(block)
    return result


def validate_layout(rows, layout):
    wanted = {(f, p) for f in SHAM_FAMILIES for p in balanced.PATTERNS}
    cases = [(f, b) for f, row in rows.items() for b in row.get("blocks", ())
             if b["layout"] == layout]
    valid = [b for _, b in cases if b["gates_pass"]]
    complete = len(cases) == len(wanted) and {(f, b["pattern"]) for f, b in cases} == wanted
    passed = sum(abs(b["net_s"]) <= LIMIT_S for b in valid)
    return {"valid_blocks": len(valid), "blocks_within_limit": passed,
            "max_abs_s": max((abs(b["net_s"]) for b in valid), default=None),
            "median_abs_s": median(abs(b["net_s"]) for b in valid) if valid else None,
            "passes": complete and passed == len(wanted)}


def graph_label(blocks):
    if len(blocks) != 2 or not all(b["gates_pass"] for b in blocks):
        return "invalid"
    for label, sign in (("lease", 1), ("eager", -1)):
        if all(sign * b["net_s"] >= LIMIT_S for b in blocks):
            return label
    return "undetermined"


def run(out):
    affinity = cpu_layout(os.sched_getaffinity(0))
    out.mkdir(parents=True)
    write = paced.shared._write_json
    write(out / "protocol.json", {
        "families": FAMILIES, "sham": SHAM_FAMILIES, "graph": GRAPH_FAMILIES,
        "count": COUNT, "seed": SEED, "threshold_s": LIMIT_S,
        "interval_s": paced.INTERVAL_S, "slo_s": paced.SLO_S,
        "submit_lag_limit_s": paced.MAX_P99_SUBMIT_LAG_S,
        "allocated_limit_bytes": paced.EXTRA_MEMORY,
        "allowed_cpus": sorted(os.sched_getaffinity(0)), "consumer_producer": affinity,
        "phase_gate": "all six split sham blocks within threshold and resource gates",
        "split_scope": "affinity of queue producer and consumer during replay only",
        "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (
            Path(__file__), Path(paced.__file__), Path(balanced.__file__),
            Path(paced.shared.__file__))},
    })
    print(f"Unprofiled CPU layout intervention: consumer/producer {affinity}.", flush=True)

    def collect(families, phase):
        rows = {}
        for family in families:
            try:
                proc = subprocess.run(
                    [sys.executable, __file__, "--worker", str(family), phase,
                     *map(str, affinity)], check=True, capture_output=True, text=True, timeout=120)
                row = json.loads(proc.stdout)
                row["worker_stderr"] = proc.stderr[-4000:]
            except (subprocess.SubprocessError, ValueError) as exc:
                row = {"error": str(exc), "worker_stderr": (getattr(exc, "stderr", None) or "")[-4000:]}
            with gzip.open(out / f"{phase}-{family}.json.gz", "wt", encoding="utf-8") as stream:
                json.dump(row, stream, separators=(",", ":"))
            rows[family] = {k: v for k, v in row.items() if k != "cells"}
            print(f"{phase} family={family}: {row.get('error', 'complete')}", flush=True)
        return rows

    shams = collect(SHAM_FAMILIES, "sham")
    gate = {mode: validate_layout(shams, mode) for mode in ("default", "split")}
    write(out / "frozen_sham_gate.json", {"outcomes": gate, "sham": shams})
    graphs = collect(GRAPH_FAMILIES, "graph") if gate["split"]["passes"] else {}
    for row in graphs.values():
        row["labels"] = {p: graph_label([b for b in row.get("blocks", ())
                                         if b["pattern"] == p]) for p in balanced.PATTERNS}
    write(out / "summary.json", {"outcomes": gate, "sham": shams,
                                 "graph": graphs, "llm_calls": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--worker", nargs=4, metavar=("FAMILY", "PHASE", "CONSUMER", "PRODUCER"))
    group.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.worker:
        f, phase, consumer, producer = args.worker
        print(json.dumps(measure(int(f), phase, (int(consumer), int(producer))),
                         separators=(",", ":")))
    else:
        run(args.output)
