#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Freeze a signed, probability-weighted probe gate on row-max; audit on transpose."""
from __future__ import annotations

import argparse
import json
import random
import statistics as stats
import subprocess
from pathlib import Path

from run_cuda_boundary_information import score
from run_cuda_diagnostic_probe import forecast, gain_us
from run_cuda_feedback_presentation import ROOT, _write_json, sha256_file
from run_cuda_precall_screen import observe
from run_cuda_probe_deploy import TASKS
from run_cuda_rank_wall_reuse import acquire, pick, wall_costs
from run_cuda_selective_rank import rank_gate
from run_cuda_selective_short_probe import FULL, SHORT

PARENTS = ((2, 32), (3, 16))
CAL = (923, 1349, 1777)
TARGETS = (751, 1063, 1327, 1511, 1747, 2069)
HORIZONS = (8_000, 16_000, 32_000, 64_000, 128_000, 256_000)
SEEDS = (19531, 19541, 19543)
ARMS = ("prior_only", "optimistic", "expected_value", "always_rank")


def bucket(ratio):
    return "low" if ratio <= 1 else "medium" if ratio <= 3 else "high"


def fit(rows):
    # Normalize by the fee forecast available at purchase time. Count zeros
    # and negative decisions; do not condition on purchases or on winners.
    groups = {}
    for name in ("low", "medium", "high"):
        group = [r for r in rows if bucket(r["ratio"]) == name]
        changed = [r for r in group if r["changed"]]
        probability = len(changed) / len(group) if group else 0.0
        signed = stats.mean(r["gross_over_fee"] for r in changed) if changed else 0.0
        fee = stats.mean(r["actual_over_fee"] for r in group) if group else None
        groups[name] = {"rows": len(group), "shapes": len({r["shape"] for r in group}),
                        "change_probability": probability, "signed_gain_if_changed": signed,
                        "expected_gain": probability * signed, "expected_fee": fee}
    return groups


def worth_buying(model, upside, fee):
    cell = model[bucket(upside / fee)]
    return cell["shapes"] >= 2 and cell["expected_gain"] > cell["expected_fee"]


def pilot_rows(archives):
    rows = []
    for archive in archives:
        protocol = json.loads((archive / "protocol.json").read_text())
        if protocol["schema"] != "routeinfra.cuda-selective-rank.v1" or protocol["operator"] != "uint32 row maximum":
            raise ValueError("expected row-max pilot receipts")
        plans = {(p["size"], p["reuse"]): p for p in json.loads((archive / "frozen_plans.json").read_text())}
        table = {}
        for row in json.loads((archive / "audit.json").read_text()):
            if row["arm"] in ("prior_only", "always_rank"):
                arms = table.setdefault((row["size"], row["reuse"], row["seed"]), {})
                if row["arm"] in arms:
                    raise ValueError("duplicate pilot arm")
                arms[row["arm"]] = row
        for (n, h, _), arms in table.items():
            base, rank = arms["prior_only"], arms["always_rank"]
            p = plans[n, h]
            fee = p["fee_s"]
            rows.append({"shape": n, "ratio": p["upside_s"] / fee,
                         "changed": base["selected"] != rank["selected"],
                         "gross_over_fee": (rank["confirmation_net_s"] - base["confirmation_net_s"]) / fee,
                         "actual_over_fee": rank["acquisition_s"] / fee})
    return rows


def run(out, archives, arch):
    model = fit(pilot_rows(archives))
    out.mkdir(parents=True, exist_ok=False)
    source = ROOT / "examples/performance_evolution/transpose_probe.cu"
    binary = out.resolve() / "transpose"
    cmd = ["nvcc", "-O3", f"-arch={arch}", str(source), "-o", str(binary)]
    subprocess.run(cmd, check=True, timeout=90)
    _write_json(out / "protocol.json", {
        "schema": "routeinfra.cuda-rank-value-transfer.v1", "compile": cmd,
        "binary_sha256": sha256_file(binary), "source_sha256": sha256_file(source),
        "runner_sha256": sha256_file(Path(__file__)),
        "gpu": subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,pci.bus_id",
                                       "--format=csv,noheader"], text=True).strip(),
        "pilot": {str(p): {name: sha256_file(p / name) for name in ("protocol.json", "frozen_plans.json", "audit.json")}
                  for p in archives},
        "model": model, "buckets": ["<=1", "(1,3]", ">3"], "minimum_distinct_pilot_shapes": 2,
        "calibration_sizes": CAL, "target_sizes": TARGETS, "parents": PARENTS,
        "horizons": HORIZONS, "seeds": SEEDS, "arms": ARMS,
        "primary": "paired expected_value net minus prior_only net, measured acquisition and confirmation charged",
        "scope": "same GPU, fresh workspace resident campaigns; historical calibration and worker startup excluded",
    })
    print("Row-max model frozen. Collecting transpose prior receipts, not refitting the gate.", flush=True)
    menu = tuple(TASKS["transpose"]["menu"])
    cal = {}
    for i, (parent, candidate) in enumerate((p, c) for p in PARENTS for c in menu if p != c):
        cal[parent, candidate] = (
            observe(binary, parent, candidate, CAL, FULL, 19100+i*11),
            observe(binary, parent, candidate, CAL, SHORT, 19200+i*11),
        )
    _write_json(out / "calibration.json", list(cal.items()))
    plans = []
    for p in PARENTS:
        for n in TARGETS:
            for h in HORIZONS:
                fs = {c: forecast(*cal[p, c], n, h) for c in menu if c != p}
                top, optimistic, upside, fee = rank_gate(fs)
                plans.append((p, n, h, fs, top, optimistic, upside, fee))
    _write_json(out / "frozen_plans.json", [
        {"parent": p, "size": n, "reuse": h, "top": top, "forecasts": list(fs.items()),
         "fee_s": fee, "upside_s": upside, "bucket": bucket(upside / fee), "optimistic": opt,
         "expected_value": worth_buying(model, upside, fee)}
        for p, n, h, fs, top, opt, upside, fee in plans])
    order = [(p, n, cs, s) for p, n, cs in sorted({(p, n, tuple(sorted(t))) for p, n, _, _, t, *_ in plans})
             for s in SEEDS]
    random.Random(19501).shuffle(order)
    ranking = {(p, n, cs, s): acquire(binary, n, cs, n+s, parent=p) for p, n, cs, s in order}
    _write_json(out / "ranking.json", [
        {"key": k, **r, "effects": list(r["effects"].items())} for k, r in ranking.items()])
    decisions = []
    for p, n, h, fs, top, opt, upside, fee in plans:
        base = pick({c: fs[c]["gross"] for c in top}, {c: fs[c]["cost"] for c in top})
        for s in SEEDS:
            r = ranking[p, n, tuple(sorted(top)), s]
            ranked = pick({c: h * gain_us(r["effects"][c]) / 1e6 for c in top}, wall_costs(r["samples"], p, top))
            for arm, buy in zip(ARMS, (False, opt, worth_buying(model, upside, fee), True), strict=True):
                decisions.append({"parent": p, "size": n, "reuse": h, "seed": s, "arm": arm,
                                  "bucket": bucket(upside/fee), "buy": buy, "selected": ranked if buy else base,
                                  "fee_forecast_s": fee, "acquisition_s": r["wall_s"] if buy else 0.0})
    _write_json(out / "frozen_decisions.json", decisions)
    print("Decisions frozen. Collecting independent transpose full-confirmation receipts.", flush=True)
    held = {(p, n, s): {} for p in PARENTS for n in TARGETS for s in SEEDS}
    order = [(p, n, s, c) for p, n, s in held for c in menu if c != p]
    random.Random(19502).shuffle(order)
    for p, n, s, c in order:
        held[p, n, s][c] = observe(binary, p, c, (n,), FULL, s+n+700)[0]
    _write_json(out / "holdout.json", [{"key": k, "receipts": list(v.items())} for k, v in held.items()])
    audit = [{**d, **score(d["selected"], d["acquisition_s"], held[d["parent"], d["size"], d["seed"]], d["reuse"])}
             for d in decisions]
    _write_json(out / "audit.json", audit)
    groups = {arm: [r for r in audit if r["arm"] == arm] for arm in ARMS}
    baseline = groups["prior_only"]
    _write_json(out / "summary.json", {
        "arms": {arm: {"rows": len(rows), "purchases": sum(r["buy"] for r in rows),
                      "mean_net_s": stats.mean(r["net_s"] for r in rows),
                      "mean_delta_s": stats.mean(r["net_s"]-b["net_s"] for r, b in zip(rows, baseline, strict=True)),
                      "missed": sum(r["missed"] for r in rows), "opportunities": sum(r["opportunity"] for r in rows)}
                 for arm, rows in groups.items()},
        "target_buckets": {
            name: {"rows": len(pairs), "changed": sum(a["selected"] != b["selected"] for a, b in pairs),
                   "profitable_purchases": sum(a["net_s"] > b["net_s"] for a, b in pairs),
                   "mean_gain_over_forecast_fee": stats.mean(
                       (a["confirmation_net_s"]-b["confirmation_net_s"]) / a["fee_forecast_s"] for a, b in pairs)}
            for name in model if (pairs := [(a, b) for a, b in zip(groups["always_rank"], baseline, strict=True)
                                           if a["bucket"] == name])
        },
        "samples": {"ranking": 6*len(ranking), "confirmation": 2*FULL*len(order)},
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--pilot", type=Path, action="append", help="row-max archive, repeatable")
    cli.add_argument("--arch", default="sm_120")
    args = cli.parse_args()
    run(args.output, args.pilot or [ROOT / "benchmark_results" / f"cuda-selective-rank{suffix}-20261204"
                                   for suffix in ("", "-repeat")], args.arch)
