#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prospective calibration/holdout of a one-shot Graph lease payback rule."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median, mean
import subprocess
import sys

import run_cuda_graph_paced_residency as paced


# Target, other, count per shape, short prefix, long prefix.
FAMILIES = (
    (160, 208, 5700, 1800, 4200), (232, 280, 5700, 2300, 5400),
    (344, 392, 5700, 2800, 4700), (464, 512, 5700, 1200, 3800),
    (176, 224, 5700, 2600, 5000), (248, 296, 5700, 2000, 4400),
    (320, 368, 5700, 3100, 5100), (416, 448, 5700, 900, 3900),
    (488, 552, 5700, 2400, 4800), (560, 624, 5700, 3200, 5500),
)
CALIBRATION = (0, 1, 2, 3)
HOLDOUT = (4, 5, 6, 7, 8, 9)
SEEDS = (2609, 2663, 2707)
PATTERNS = ("short", "long")
STRATEGIES = ("always_eager", "histogram", "locality")


def workloads(family):
    a, b, count, short, long = FAMILIES[family]
    return {name: ((a,) * hits + (b, a) * (count - hits) + (b,) * hits, hits)
            for name, hits in zip(PATTERNS, (short, long), strict=True)}


def audit(row, pattern):
    cells = {c["arm"]: c for c in row["cells"] if c["pattern"] == pattern}
    eager, lease = cells["eager"], cells["lease"]
    savings = []
    for base, child in zip(eager["rows"], lease["rows"], strict=True):
        if (base[0], base[6]) != (child[0], child[6]):
            raise ValueError("paired requests differ in shape or fixture")
        if child[1] == "replay":
            savings.append(base[4] - child[4])
    return {"seed": row["seed"], **paced.compare(eager, lease),
            "capture_s": lease["capture_s"],
            "saving_per_replay_s": mean(savings),
            "p99_s": {key: cell["p99_from_due_s"] for key, cell in cells.items()},
            "peak_extra_bytes": lease["additional_allocated_bytes"]}


def fit(calibration):
    if set(calibration) != set(CALIBRATION):
        raise ValueError("fit must receive exactly the frozen calibration families")
    estimates = []
    for family, cases in calibration.items():
        good = [a for reps in cases.values() for a in reps if a.get("gates_pass")]
        if all(any(a["seed"] == seed for a in good) for seed in SEEDS):
            estimates.append({"family": family,
                              "capture_s": median(a["capture_s"] for a in good),
                              "saving_per_replay_s": median(
                                  a["saving_per_replay_s"] for a in good)})
    if len(estimates) < 3:
        return {"status": "insufficient_calibration", "families": estimates}
    return {"status": "frozen", "families": estimates,
            **{key: median(r[key] for r in estimates)
               for key in ("capture_s", "saving_per_replay_s")}}


def decisions(rule, count, prefix):
    return {"always_eager": "eager", **{
        name: ("lease" if rule["status"] == "frozen" and
               hits * rule["saving_per_replay_s"] - rule["capture_s"] >= paced.MIN_NET_S
               else "eager")
        for name, hits in (("histogram", count), ("locality", prefix))
    }}


def score(horizon, repeats, selected):
    labels = {a["decision"] for a in repeats}
    label = (next(iter(labels)) if len(labels) == 1 else
             "invalid" if "invalid" in labels else "mixed")
    # Uncertified contexts remain in coverage; they do not get an imputed payoff.
    observed = None if "invalid" in labels else median(
        a["net_service_wall_s"] for a in repeats)
    return {"scheduled_hits": horizon, "observed_lease_net_s": observed,
            "label": label, "decisions": selected, "repeats": repeats,
            "policy_net_s": {name: (None if observed is None else
                                   observed if action == "lease" else 0.0)
                             for name, action in selected.items()}}


def run(out):
    out.mkdir(parents=True)
    write = paced.shared._write_json
    print("Calibrating capture payback on disjoint families; testing histogram "
          "versus scheduled locality on new paced trace siblings.", flush=True)
    write(out / "protocol.json", {
        "families": FAMILIES, "calibration": CALIBRATION, "holdout": HOLDOUT, "seeds": SEEDS,
        "interval_s": paced.INTERVAL_S, "slo_s": paced.SLO_S,
        "submit_lag_limit_s": paced.MAX_P99_SUBMIT_LAG_S,
        "allocated_limit_bytes": paced.EXTRA_MEMORY, "minimum_net_s": paced.MIN_NET_S,
        "outcome": "parent cumulative service minus child cumulative service minus capture",
        "unit": "whole family; two sibling traces and three fixture/process repeats",
        "row_columns": ("shape", "path", "submit_lag_s", "queue_wait_s", "service_s",
                        "completion_from_due_s", "fixture"),
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (Path(__file__), Path(paced.__file__),
                                    Path(paced.shared.__file__))},
    })

    def collect(families):
        result = {}
        for family in families:
            result[family] = {p: [] for p in PATTERNS}
            for seed in SEEDS:
                try:
                    proc = subprocess.run(
                        [sys.executable, __file__, "--worker", str(family), str(seed)],
                        check=True, capture_output=True, text=True, timeout=90)
                    row = json.loads(proc.stdout)
                    audits = {p: audit(row, p) for p in PATTERNS}
                except (subprocess.SubprocessError, ValueError) as error:
                    row = {"error": str(error), "stderr": (
                        (error.stderr or "")[-4000:]
                        if isinstance(error, subprocess.CalledProcessError) else "")}
                    audits = {p: {"seed": seed, "decision": "invalid",
                                  "gates_pass": False, "worker_error": True}
                              for p in PATTERNS}
                write(out / f"family-{family}-seed-{seed}.json", row)
                for p in PATTERNS:
                    result[family][p].append(audits[p])
                print(f"family={family} seed={seed} " + ", ".join(
                    f"{p}:{audits[p]['decision']}" for p in PATTERNS), flush=True)
        return result

    calibrated = collect(CALIBRATION)
    rule = fit(calibrated)
    write(out / "calibration.json", calibrated)
    frozen = {f: {p: decisions(rule, FAMILIES[f][2], hits)
                  for p, (_, hits) in workloads(f).items()} for f in HOLDOUT}
    write(out / "frozen_rule.json", {"rule": rule, "holdout_actions": frozen})
    measured = collect(HOLDOUT)
    families = {f: {p: score(hits, measured[f][p], frozen[f][p])
                    for p, (_, hits) in workloads(f).items()} for f in HOLDOUT}
    cells = [c for f in families.values() for c in f.values()]
    eligible = [f for f, cases in families.items()
                if all(c["observed_lease_net_s"] is not None for c in cases.values())]
    # Equal weight to each complete family, regardless of number of requests/seed repeats.
    family_payoffs = {f: {name: mean(c["policy_net_s"][name]
                                    for c in families[f].values())
                          for name in STRATEGIES} for f in eligible}
    write(out / "summary.json", {
        "rule": rule, "holdout": families, "eligible_families": eligible,
        "family_mean_net_s": family_payoffs,
        "covered_family_mean_net_s": {
            name: mean(r[name] for r in family_payoffs.values()) if eligible else None
            for name in STRATEGIES},
        "stable_reversals": [f for f, c in families.items()
                             if c["short"]["label"] == "eager" and c["long"]["label"] == "lease"],
        "coverage": {label: sum(c["label"] == label for c in cells)
                     for label in ("lease", "eager", "mixed", "undetermined", "invalid")},
        "llm_calls": 0,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_mutually_exclusive_group(required=True)
    tasks.add_argument("--output", type=Path)
    tasks.add_argument("--worker", nargs=2, type=int)
    args = parser.parse_args()
    if args.worker:
        f, seed = args.worker
        print(json.dumps(paced.worker(f, seed, shapes=FAMILIES[f][:2], workloads=workloads(f))))
    else:
        run(args.output)
