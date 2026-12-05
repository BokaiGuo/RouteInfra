#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Independent fine-resolution and large-effect gates for paced Flash replay."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import run_cuda_graph_balanced_residency as balanced
import run_cuda_graph_cpu_layout as layout
import run_cuda_graph_paced_residency as paced


# target, alternate, count per shape, short and long replay horizon
TRACKS = {
    "fine": {"sham": .005, "effect": .005, "families": (
        (192, 272, 6400, 3600, 5700), (432, 512, 6400, 3800, 6100))},
    "robust": {"sham": .015, "effect": .020, "families": (
        (128, 240, 10400, 1, 10200), (224, 384, 10400, 1, 10200),
        (400, 560, 10400, 1, 10200))},
}
SEED = 3527


def workloads(track, family):
    a, b, n, short, long = TRACKS[track]["families"][family]
    return {p: ((a,) * h + (b, a) * (n - h) + (b,) * h, h)
            for p, h in zip(balanced.PATTERNS, (short, long), strict=True)}


def plan(family, phase):
    specs = [(p, o) for j, p in enumerate(balanced.PATTERNS)
             for o in (balanced.ORIENTATIONS if phase == "effect" else
                       (balanced.ORIENTATIONS[(family + j) % 2],))]
    random.Random(SEED + family).shuffle(specs)
    return specs


def measure(track, family, phase, affinity):
    specs = plan(family, phase)
    order = [(p, "lease" if phase == "effect" and label == "B" else "eager", False,
              affinity) for p, o in specs for label in o]
    row = paced.worker(family, SEED + 100 * (phase == "effect") + family,
                       shapes=TRACKS[track]["families"][family][:2],
                       workloads=workloads(track, family), order=order)
    row["blocks"] = [balanced.block_result((p, phase, o), row["cells"][i * 4:i * 4 + 4])
                     for i, (p, o) in enumerate(specs)]
    return row


def sham_gate(row, limit):
    blocks = row.get("blocks", [])
    return (len(blocks) == 2 and {b["pattern"] for b in blocks} == set(balanced.PATTERNS)
            and all(b["gates_pass"] and abs(b["net_s"]) <= limit for b in blocks))


def label(row, pattern, limit):
    blocks = [b for b in row.get("blocks", []) if b["pattern"] == pattern]
    if {b["orientation"] for b in blocks} != set(balanced.ORIENTATIONS) \
            or not all(b["gates_pass"] for b in blocks):
        return "invalid"
    for action, sign in (("lease", 1), ("eager", -1)):
        if all(sign * b["net_s"] >= limit for b in blocks):
            return action
    return "undetermined"


def host_snapshot():
    paths = ("/sys/devices/system/cpu/isolated", "/proc/loadavg", "/proc/pressure/cpu",
             "/proc/stat", "/proc/driver/nvidia/version")
    return {p: Path(p).read_text().strip() if Path(p).exists() else None for p in paths}


def run(out):
    allowed = os.sched_getaffinity(0)
    affinity = layout.cpu_layout(allowed)
    out.mkdir(parents=True)
    write = paced.shared._write_json
    write(out / "protocol.json", {
        "tracks": TRACKS, "fine_affinity": affinity, "robust_affinity": None,
        "allowed": sorted(allowed), "seed": SEED, "interval_s": paced.INTERVAL_S,
        "slo_s": paced.SLO_S, "submit_lag_limit_s": paced.MAX_P99_SUBMIT_LAG_S,
        "allocated_limit_bytes": paced.EXTRA_MEMORY,
        "design": "family-local eager/eager screen; no retesting failed families; "
                  "effect uses independent worker and seed; robust replication needs >=2 reversals",
        "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (
            Path(__file__), Path(paced.__file__), Path(balanced.__file__),
            Path(layout.__file__), Path(paced.shared.__file__))}})

    def collect(track, family, phase):
        name = f"{track}-{family}-{phase}"
        cpu = [str(c) for c in affinity] if track == "fine" else []
        before = host_snapshot()
        try:
            proc = subprocess.run(
                [sys.executable, __file__, "--worker", track, str(family), phase, *cpu],
                check=True, capture_output=True, text=True, timeout=150)
            row = json.loads(proc.stdout)
            row["worker_stderr"] = proc.stderr[-4000:]
        except (subprocess.SubprocessError, ValueError) as err:
            row = {"error": str(err), "worker_stderr": (getattr(err, "stderr", None) or "")[-4000:]}
        row["host_before"], row["host_after"] = before, host_snapshot()
        with gzip.open(out / f"{name}.json.gz", "wt", encoding="utf-8") as stream:
            json.dump(row, stream, separators=(",", ":"))
        print(f"{name}: {row.get('error', 'complete')}", flush=True)
        return {**{k: v for k, v in row.items() if k != "cells"},
                "requests": sum(len(c["rows"]) for c in row.get("cells", [])),
                "checks": sum(c["correctness_checks"] for c in row.get("cells", []))}

    results = {}
    for track, cfg in TRACKS.items():
        rows = {i: {"sham": collect(track, i, "sham")} for i in range(len(cfg["families"]))}
        for row in rows.values():
            row["screen_passed"] = sham_gate(row["sham"], cfg["sham"])
        write(out / f"{track}-frozen_screen.json", rows)
        for i, row in rows.items():
            if row["screen_passed"]:
                row["effect"] = collect(track, i, "effect")
                row["labels"] = {p: label(row["effect"], p, cfg["effect"])
                                 for p in balanced.PATTERNS}
        results[track] = {"families": rows, "reversals": [
            i for i, row in rows.items() if row.get("labels") == {"short": "eager", "long": "lease"}]}
    write(out / "summary.json", {"tracks": results, "llm_calls": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path)
    group.add_argument("--worker", nargs="+")
    args = parser.parse_args()
    if args.worker:
        track, family, phase, *cpus = args.worker
        print(json.dumps(measure(track, int(family), phase, tuple(map(int, cpus)) or None),
                         separators=(",", ":")))
    else:
        run(args.output)
