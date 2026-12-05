#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Measure real inline Graph rebuilding on same-frequency paced traces."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys

import run_cuda_graph_balanced_residency as balanced
import run_cuda_graph_paced_residency as paced


FAMILIES = ((184, 256), (272, 360), (416, 496))
BURSTS, PER_BURST = 5, 2040
SHAM_S, EFFECT_S = .015, .020
SEED = 3691


def workloads(family, *, families=FAMILIES):
    a, b = families[family]
    n = BURSTS * PER_BURST
    return {"short": (((a, a, b, b) + (a, b) * (PER_BURST - 2)) * BURSTS, 0),
            "long": ((a,) * n + (b,) * n, n - 2)}


def expected_captures(values, target, limit):
    state = paced.Recapture(target, limit)
    return [slot for slot, shape in enumerate(values) if state.step(slot, shape)[2]]


def contrast(base, child):
    if not all((a[0], a[6]) == (b[0], b[6])
               for a, b in zip(base["rows"], child["rows"], strict=True)):
        raise ValueError("unmatched shape or fixture")
    captures = child.get("inline_captures", [])
    net = base["service_s"] - child["service_s"]
    return {"net_s": net, "captures": captures, "inline_capture_s": sum(c[1] for c in captures),
            "gates_pass": balanced.passes(base) and balanced.passes(child),
            "p99_from_due_s": [c["p99_from_due_s"] for c in (base, child)],
            "max_from_due_s": [max(row[5] for row in c["rows"]) for c in (base, child)],
            "capture_request_from_due_s": [child["rows"][slot][5] for slot, _ in captures]}


def measure(family, sham, *, families=FAMILIES, pacer=paced.paced, replicate=0,
            capture_window=0, recapture_limit=BURSTS):
    specs = [(p, o) for p in ("short", "long")
             for o in ((balanced.ORIENTATIONS[(family + (p == "long") + replicate) % 2],)
                       if sham else balanced.ORIENTATIONS)]
    if (family + replicate) % 2:
        specs.reverse()
    order = [(p, "eager" if sham or v == "A" else "recapture") for p, o in specs for v in o]
    cases = workloads(family, families=families)
    result = paced.worker(family, SEED + family + (100 if sham else 0) + 1000 * replicate,
                          shapes=families[family], workloads=cases, order=order,
                          recapture_limit=recapture_limit, pacer=pacer)
    blocks = []
    for i, (p, o) in enumerate(specs):
        windows = result["cells"][4 * i:4 * i + 4]
        for cell in windows:
            if cell["arm"] == "recapture":
                expected = expected_captures(cases[p][0], families[family][0],
                                             recapture_limit)
                paths = cell["paths"]
                if ([slot for slot, _ in cell["inline_captures"]] != expected
                        or paths["capture_replay"] != len(expected)
                        or paths["evict_eager"] != len(expected)
                        or paths["replay"] != cases[p][1]):
                    raise ValueError("measured execution violates frozen Graph lifecycle")
        pairs = []
        for j in (0, 2):
            pair = dict(zip(o[j:j + 2], windows[j:j + 2], strict=True))
            comparison = contrast(pair["A"], pair["B"])
            if capture_window:
                child = pair["B"]
                local = [paced.p99([r[2] for r in child["rows"][slot:slot + capture_window]])
                         for slot, _ in child.get("inline_captures", ())]
                comparison["capture_window_submit_p99_s"] = local
                comparison["gates_pass"] &= all(t <= paced.MAX_P99_SUBMIT_LAG_S for t in local)
            pairs.append(comparison)
        blocks.append({"pattern": p, "orientation": o, "pairs": pairs,
                       "net_s": mean(r["net_s"] for r in pairs),
                       "inline_capture_s": mean(r["inline_capture_s"] for r in pairs),
                       "gates_pass": all(r["gates_pass"] for r in pairs)})
    return {**result, "blocks": blocks}


def label(blocks, pattern):
    matched = [b for b in blocks if b["pattern"] == pattern]
    if len(matched) != 2 or not all(b["gates_pass"] for b in matched):
        return "invalid"
    if all(b["net_s"] >= EFFECT_S for b in matched):
        return "lease"
    if all(b["net_s"] <= -EFFECT_S for b in matched):
        return "eager"
    return "undetermined"


def run(out):
    out.mkdir(parents=True)
    write = paced.shared._write_json
    write(out / "protocol.json", {
        "families": FAMILIES, "bursts": BURSTS, "per_burst": PER_BURST, "seed": SEED,
        "sham_s": SHAM_S, "effect_s": EFFECT_S, "interval_s": paced.INTERVAL_S,
        "p99_slo_s": paced.SLO_S, "p99_submit_lag_s": paced.MAX_P99_SUBMIT_LAG_S,
        "extra_memory_bytes": paced.EXTRA_MEMORY,
        "admission": "two adjacent target requests; single slot; at most five builds",
        "net": "parent service minus child service; inline capture included once",
        "advance": "at least two eligible families achieve positive/negative reversal",
        "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (
            Path(__file__), Path(paced.__file__), Path(balanced.__file__),
            Path(paced.shared.__file__))}})

    def collect(f, sham):
        phase = "sham" if sham else "effect"
        try:
            proc = subprocess.run([sys.executable, __file__, "--worker", str(f), phase],
                                  check=True, capture_output=True, text=True, timeout=150)
            row = json.loads(proc.stdout)
        except (subprocess.SubprocessError, ValueError) as exc:
            row = {"error": str(exc), "stderr": (getattr(exc, "stderr", None) or "")[-4000:]}
        with gzip.open(out / f"{phase}-{f}.json.gz", "wt", encoding="utf-8") as stream:
            json.dump(row, stream, separators=(",", ":"))
        print(f"{phase} {f}: {row.get('error', 'complete')}", flush=True)
        return {**{k: v for k, v in row.items() if k != "cells"},
                "requests": sum(len(c["rows"]) for c in row.get("cells", [])),
                "checks": sum(c["correctness_checks"] for c in row.get("cells", []))}

    families = {f: {"sham": collect(f, True)} for f in range(len(FAMILIES))}
    for row in families.values():
        blocks = row["sham"].get("blocks", [])
        row["screen_passed"] = (len(blocks) == 2 and
                                all(b["gates_pass"] and abs(b["net_s"]) <= SHAM_S for b in blocks))
    write(out / "frozen_screen.json", families)
    for f, row in families.items():
        if row["screen_passed"]:
            row["effect"] = collect(f, False)
            row["labels"] = {p: label(row["effect"].get("blocks", []), p)
                             for p in ("short", "long")}
    reversals = [f for f, r in families.items()
                 if r.get("labels") == {"short": "eager", "long": "lease"}]
    write(out / "summary.json", {"families": families, "reversals": reversals,
                                 "advance": len(reversals) >= 2, "llm_calls": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--worker", nargs=2)
    group.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.worker:
        f, phase = args.worker
        print(json.dumps(measure(int(f), phase == "sham"), separators=(",", ":")))
    else:
        run(args.output)
