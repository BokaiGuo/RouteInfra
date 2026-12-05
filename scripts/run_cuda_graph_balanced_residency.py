#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Balanced full-trace Flash Graph measurements with eager/eager shams."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random
from statistics import mean
import subprocess
import sys

import run_cuda_graph_paced_residency as paced


# (target, other, short replay horizon, long replay horizon)
FAMILIES = (
    (136, 184, 800, 5000), (264, 312, 2400, 5750), (472, 520, 3300, 6200),
    (152, 200, 1000, 6200), (288, 336, 2300, 5750),
    (376, 424, 3500, 6200), (504, 584, 1700, 5200),
)
CALIBRATION, HOLDOUT = (0, 1, 2), (3, 4, 5, 6)
COUNT = 6400
SEED = 2819
PATTERNS = ("short", "long")
ORIENTATIONS = ("ABBA", "BAAB")


def workloads(family):
    a, b, short, long = FAMILIES[family]
    return {p: ((a,) * hits + (b, a) * (COUNT - hits) + (b,) * hits, hits)
            for p, hits in zip(PATTERNS, (short, long), strict=True)}


def blocks(family):
    plan = [(p, kind, orientation) for p in PATTERNS
            for kind, orientations in (
                ("effect", ORIENTATIONS),
                ("sham", (ORIENTATIONS[(family + PATTERNS.index(p)) % 2],)))
            for orientation in orientations]
    random.Random(SEED + family).shuffle(plan)
    return plan


def passes(cell):
    return (cell["p99_submit_lag_s"] <= paced.MAX_P99_SUBMIT_LAG_S
            and cell["p99_from_due_s"] <= paced.SLO_S
            and cell["additional_allocated_bytes"] <= paced.EXTRA_MEMORY)


def contrast(base, child):
    replay = other = 0.0
    for a, b in zip(base["rows"], child["rows"], strict=True):
        if (a[0], a[6]) != (b[0], b[6]):
            raise ValueError("shape or fixture mismatch")
        if b[1] == "replay":
            replay += a[4] - b[4]
        else:
            other += a[4] - b[4]
    return {"net_s": replay + other - child["capture_s"], "replay_s": replay,
            "eager_path_s": other, "capture_s": child["capture_s"],
            "gates_pass": passes(base) and passes(child)}


def block_result(spec, cells):
    pattern, kind, orientation = spec
    pairs = []
    for start in (0, 2):
        labels, matched = orientation[start:start + 2], cells[start:start + 2]
        a, b = (matched[labels.index(label)] for label in "AB")
        if a["pattern"] != pattern or b["pattern"] != pattern or a["arm"] != "eager" \
                or b["arm"] != ("lease" if kind == "effect" else "eager"):
            raise ValueError("window does not match protocol")
        pairs.append(contrast(a, b))
    return {"pattern": pattern, "kind": kind, "orientation": orientation, "pairs": pairs,
            "gates_pass": all(p["gates_pass"] for p in pairs),
            **{key: mean(p[key] for p in pairs)
               for key in ("net_s", "replay_s", "eager_path_s", "capture_s")}}


def measure(family):
    plan = blocks(family)
    order = [(p, "lease" if kind == "effect" and label == "B" else "eager")
             for p, kind, orientation in plan for label in orientation]
    result = paced.worker(family, SEED + family, shapes=FAMILIES[family][:2],
                          workloads=workloads(family), order=order)
    result["blocks"] = [block_result(spec, result["cells"][4 * i:4 * i + 4])
                        for i, spec in enumerate(plan)]
    return result


def calibrate(results):
    if set(results) != set(CALIBRATION):
        raise ValueError("calibration families must be complete and disjoint")
    sham = [abs(b["net_s"]) for row in results.values() for b in row.get("blocks", ())
            if b["kind"] == "sham" and b["gates_pass"]]
    return max(paced.MIN_NET_S, max(sham)) if len(sham) == len(CALIBRATION) * 2 else None


def classify(blocks_, minimum):
    effects = [b for b in blocks_ if b["kind"] == "effect"]
    sham = [b for b in blocks_ if b["kind"] == "sham"]
    if (len(effects) != 2 or len(sham) != 1
            or not all(b["gates_pass"] for b in blocks_)):
        return "invalid"
    if minimum is None or abs(sham[0]["net_s"]) > minimum:
        return "unresolved_noise"
    if all(b["net_s"] >= minimum for b in effects):
        return "lease"
    if all(b["net_s"] <= -minimum for b in effects):
        return "eager"
    return "undetermined"


def run(out):
    out.mkdir(parents=True)
    write = paced.shared._write_json
    write(out / "protocol.json", {
        "families": FAMILIES, "calibration": CALIBRATION, "holdout": HOLDOUT,
        "requests_per_shape": COUNT, "base_seed": SEED, "interval_s": paced.INTERVAL_S,
        "slo_s": paced.SLO_S, "submit_lag_limit_s": paced.MAX_P99_SUBMIT_LAG_S,
        "allocated_limit_bytes": paced.EXTRA_MEMORY, "minimum_effect_s": paced.MIN_NET_S,
        "noise_threshold": "max(5 ms, largest absolute valid calibration sham block mean)",
        "label": "both effect orientations outside threshold in same direction; sham within",
        "advance": "all holdout shams within threshold and >=2 stable reversals across families",
        "blocks": {f: blocks(f) for f in CALIBRATION + HOLDOUT},
        "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (
            Path(__file__), Path(paced.__file__), Path(paced.shared.__file__))},
    })
    print("Measuring balanced full-trace Graph lease and eager/eager sham.", flush=True)

    def collect(families):
        results = {}
        for f in families:
            try:
                proc = subprocess.run([sys.executable, __file__, "--worker", str(f)],
                                      check=True, text=True, capture_output=True, timeout=150)
                row = json.loads(proc.stdout)
                row["worker_stderr"] = proc.stderr[-4000:]
            except (subprocess.SubprocessError, ValueError) as exc:
                row = {"family": f, "error": str(exc),
                       "worker_stderr": (exc.stderr or "")[-4000:]
                       if isinstance(exc, subprocess.CalledProcessError) else ""}
            with gzip.open(out / f"family-{f}.json.gz", "wt", encoding="utf-8") as stream:
                json.dump(row, stream, separators=(",", ":"))
            results[f] = {k: v for k, v in row.items() if k != "cells"}
            results[f]["windows"] = [
                {**{k: v for k, v in c.items() if k != "rows"}, "requests": len(c["rows"])}
                for c in row.get("cells", ())]
            print(f"family={f}: " + row.get("error", "complete"), flush=True)
        return results

    calibration = collect(CALIBRATION)
    minimum = calibrate(calibration)
    write(out / "frozen_resolution.json", {"threshold_s": minimum, "calibration": calibration})
    held = collect(HOLDOUT)
    for row in held.values():
        row["labels"] = {p: classify([b for b in row.get("blocks", ())
                                     if b["pattern"] == p], minimum) for p in PATTERNS}
    reversals = [f for f, row in held.items() if row["labels"] == {"short": "eager", "long": "lease"}]
    advance = len(reversals) >= 2 and all(
        label not in ("invalid", "unresolved_noise")
        for row in held.values() for label in row["labels"].values())
    write(out / "summary.json", {"threshold_s": minimum, "holdout": held,
                                 "stable_reversals": reversals, "advance": advance, "llm_calls": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path)
    group.add_argument("--worker", type=int)
    args = parser.parse_args()
    if args.worker is None:
        run(args.output)
    else:
        print(json.dumps(measure(args.worker), separators=(",", ":")))
