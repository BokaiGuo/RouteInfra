#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prospective split of confirmation veto and candidate-switch acquisition."""
from __future__ import annotations

import argparse
import random
import statistics as stats
import subprocess
from pathlib import Path

from run_cuda_boundary_information import score
from run_cuda_diagnostic_probe import forecast, gain_us, point
from run_cuda_feedback_presentation import ROOT, _write_json, sha256_file
from run_cuda_precall_screen import audit_outcome, observe
from run_cuda_probe_deploy import TASKS
from run_cuda_rank_wall_reuse import acquire, pick, wall_costs
from run_cuda_rank_value_transfer import PARENTS
from run_cuda_selective_short_probe import FULL, MENU as REDUCTION_MENU, PARENT as REDUCTION_PARENT, SHORT

CAL = (809, 1177, 1493, 1817)
TARGETS = (691, 1103, 1439, 1699, 1933, 2017, 2131, 2329)
HORIZONS = (8_000, 24_000, 64_000, 128_000, 256_000)
SEEDS = (24203, 24223, 24229)
ARMS = ("prior", "selective_veto", "selective_switch", "split", "always_veto", "always_switch")

ROWMAX_CAL = (607, 1051, 1459, 1847)
ROWMAX_TARGETS = (419, 911, 1297, 1667, 2039, 2213, 2531, 2903)
# Historical row-max audit identified 2111; 1267 is a familiar
# non-switch contrast. Both use a fixed lead/rival and fresh measurements.
CONTROLS = {2111: "switch_pilot_positive", 1267: "switch_pilot_negative"}
CONTROL_TOP = ((2, 32), (2, 128))


def gates(a, b, outside):
    """Separate loss from keeping the purchase and gain from changing it."""
    if point(a) <= 0:
        return {"veto": 0.0, "switch": 0.0}
    floor = (0.0 if outside else a["gross_low"]) - a["cost_high"]
    # Charge the same conservative fee forecast for both actions, despite
    # the smaller veto receipt; actual fees are charged in the audit.
    return {"veto": max(0.0, -floor) - a["short_max"],
            "switch": max(0.0, b["gross_high"] - b["cost_low"] - max(0.0, floor))
            - max(a["short_max"], b["short_max"])}


def update(method, parent, top, reuse, receipt):
    tested = top[:1] if method == "veto" else top
    costs = wall_costs(receipt["samples"], parent, tested)
    gross = {c: reuse * gain_us(receipt["effects"][c]) / 1e6 for c in tested}
    result = pick(gross, costs)
    # A switch-only treatment cannot veto the prior confirmation.
    return top[0] if method == "switch" and result is None else result


def action(arm, base, margins):
    if base is None or arm == "prior":
        return None
    if arm == "split":
        best = max(margins, key=margins.get)
        return best if margins[best] > 0 else None
    mode, method = arm.split("_")
    return method if mode == "always" or margins[method] > 0 else None


def run(out, arch, workload="transpose"):
    out.mkdir(parents=True, exist_ok=False)
    rowmax = workload == "row_max"
    calibration, targets = (ROWMAX_CAL, (*ROWMAX_TARGETS, *CONTROLS)) if rowmax else (CAL, TARGETS)
    horizons = (*HORIZONS, 512_000, 1_024_000) if rowmax else HORIZONS
    parents = (REDUCTION_PARENT,) if rowmax else PARENTS
    menu = (REDUCTION_PARENT, *REDUCTION_MENU) if rowmax else tuple(TASKS["transpose"]["menu"])
    source = ROOT / "examples/performance_evolution" / ("row_sum_probe.cu" if rowmax else "transpose_probe.cu")
    binary = out.resolve() / workload
    flags = ["-DROUTEINFRA_ROW_MAX"] if rowmax else []
    cmd = ["nvcc", "-O3", f"-arch={arch}", *flags, str(source), "-o", str(binary)]
    subprocess.run(cmd, check=True, timeout=90)
    _write_json(out / "protocol.json", {
        "schema": "routeinfra.cuda-veto-switch.v1", "compile": cmd,
        "binary_sha256": sha256_file(binary), "source_sha256": sha256_file(source),
        "runner_sha256": sha256_file(Path(__file__)),
        "gpu": subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,pci.bus_id",
                                       "--format=csv,noheader"], text=True).strip(),
        "workload": workload, "calibration": calibration, "targets": targets, "horizons": horizons,
        "seeds": SEEDS, "parents": parents, "arms": ARMS, "full_pairs": FULL,
        "historical_controls": CONTROLS if rowmax else {}, "control_top": CONTROL_TOP if rowmax else None,
        "aggregate": "exclude historical controls from transfer summary",
        "veto_samples": 4, "switch_samples": 6,
        "gate": "only act on prior confirm; extrapolation beyond calibration takes no lower gain credit",
        "primary": "split versus prior, net seconds per replay with all acquired and confirmation wall charged",
        "scope": "ready resident workers and fresh workspaces; excludes historical calibration and startup",
    })
    print(f"Protocol frozen; collecting {workload} calibration.", flush=True)
    cal = {}
    for i, (p, c) in enumerate((p, c) for p in parents for c in menu if p != c):
        cal[p, c] = (observe(binary, p, c, calibration, FULL, 24000+i*11),
                     observe(binary, p, c, calibration, SHORT, 24400+i*11))
    _write_json(out / "calibration.json", list(cal.items()))
    plans = []
    requests = set()
    for p in parents:
        for n in targets:
            cohort = CONTROLS.get(n, "transfer") if rowmax else "transfer"
            for h in horizons:
                fs = {c: forecast(*cal[p, c], n, h) for c in menu if c != p}
                top = (tuple(sorted(fs, key=lambda c: (-point(fs[c]), c))[:2])
                       if cohort == "transfer" else CONTROL_TOP)
                base = top[0] if point(fs[top[0]]) > 0 or cohort != "transfer" else None
                margins = gates(fs[top[0]], fs[top[1]], not min(calibration) <= n <= max(calibration))
                methods = {arm: action(arm, base, margins) for arm in ARMS}
                plans.append({"parent": p, "size": n, "reuse": h, "top": top, "prior": base, "cohort": cohort,
                              "margins_s": margins, "forecasts": list(fs.items()), "methods": methods})
                requests.update((p, n, top[:1] if m == "veto" else tuple(sorted(top)))
                                for m in methods.values() if m is not None)
    _write_json(out / "frozen_plans.json", plans)
    print("Probe choices frozen; acquiring four-sample veto and six-sample switching receipts.", flush=True)
    order = [(p, n, cs, s) for p, n, cs in sorted(requests) for s in SEEDS]
    random.Random(24201).shuffle(order)
    receipts = {(p, n, cs, s): acquire(binary, n, cs, n+s, parent=p) for p, n, cs, s in order}
    _write_json(out / "acquisitions.json", [
        {"key": k, **r, "effects": list(r["effects"].items())} for k, r in receipts.items()])
    decisions = []
    for d in plans:
        p, n, h, top = (d[k] for k in ("parent", "size", "reuse", "top"))
        for s in SEEDS:
            for arm, method in d["methods"].items():
                r = receipts[p, n, top[:1] if method == "veto" else tuple(sorted(top)), s] if method else None
                selected = update(method, p, top, h, r) if r else d["prior"]
                decisions.append({
                    "parent": p, "size": n, "reuse": h, "seed": s, "arm": arm, "method": method,
                    "prior": d["prior"], "selected": selected, "acquisition_s": r["wall_s"] if r else 0.0,
                    "cohort": d["cohort"], "rival": top[1],
                })
    _write_json(out / "frozen_decisions.json", decisions)
    print("Decisions frozen; collecting independent full-menu confirmations.", flush=True)
    held = {(p, n, s): {} for p in parents for n in targets for s in SEEDS}
    jobs = [(p, n, s, c) for p, n, s in held for c in menu if c != p]
    random.Random(24202).shuffle(jobs)
    for p, n, s, c in jobs:
        held[p, n, s][c] = observe(binary, p, c, (n,), FULL, n+s+2500)[0]
    _write_json(out / "holdout.json", [{"key": k, "receipts": list(v.items())} for k, v in held.items()])
    audit = [{**d, **score(d["selected"], d["acquisition_s"], held[d["parent"], d["size"], d["seed"]], d["reuse"])}
             for d in decisions]
    _write_json(out / "audit.json", audit)
    control_summary = {}
    for cohort in set(r["cohort"] for r in audit) - {"transfer"}:
        rows = [r for r in audit if r["cohort"] == cohort and r["arm"] == "always_switch"]
        possible = []
        captured = []
        for r in rows:
            observed = held[r["parent"], r["size"], r["seed"]]
            lead = audit_outcome(observed[r["prior"]], r["reuse"])
            rival = audit_outcome(observed[r["rival"]], r["reuse"])
            good = rival > 0 and rival - lead > r["acquisition_s"]
            possible.append(good)
            captured.append(good and r["selected"] == r["rival"])
        control_summary[cohort] = {
            "rows": len(rows), "paying_opportunities": sum(possible), "captured": sum(captured),
            "switches": sum(r["selected"] != r["prior"] for r in rows),
        }
    audit = [r for r in audit if r["cohort"] == "transfer"]
    base = [r for r in audit if r["arm"] == "prior"]
    summary = {}
    for arm in ARMS:
        rows = [r for r in audit if r["arm"] == arm]
        delta = [r["net_s"]-b["net_s"] for r, b in zip(rows, base, strict=True)]
        summary[arm] = {
            "rows": len(rows), "veto_probes": sum(r["method"] == "veto" for r in rows),
            "switch_probes": sum(r["method"] == "switch" for r in rows),
            "confirm_to_stop": sum(r["prior"] is not None and r["selected"] is None for r in rows),
            "candidate_switches": sum(r["selected"] is not None and r["selected"] != r["prior"] for r in rows),
            "profitable_purchases": sum(v > 0 for v in delta),
            "mean_net_s": stats.mean(r["net_s"] for r in rows), "paired_delta_s": stats.mean(delta),
            "mean_acquisition_s": stats.mean(r["acquisition_s"] for r in rows),
            "missed": sum(r["missed"] for r in rows), "opportunities": sum(r["opportunity"] for r in rows),
            "unprofitable": sum(r["unprofitable_confirmation"] for r in rows),
        }
    summary["samples"] = {"veto": sum(len(r["samples"]) for k, r in receipts.items() if len(k[2]) == 1),
                          "switch": sum(len(r["samples"]) for k, r in receipts.items() if len(k[2]) == 2),
                          "confirmation": 2*FULL*len(jobs)}
    if control_summary:
        summary["controls"] = control_summary
    _write_json(out / "summary.json", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--arch", default="sm_120")
    cli.add_argument("--workload", choices=("transpose", "row_max"), default="transpose")
    args = cli.parse_args()
    run(args.output, args.arch, args.workload)
