#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prospective value-of-information gate for row-max candidate switching."""
from __future__ import annotations

import argparse
import json
import random
import statistics as stats
import subprocess
from pathlib import Path

from run_cuda_diagnostic_probe import forecast, point
from run_cuda_feedback_presentation import ROOT, _write_json, sha256_file
from run_cuda_precall_screen import audit_outcome, observe
from run_cuda_rank_wall_reuse import acquire
from run_cuda_selective_short_probe import FULL, MENU
from run_cuda_veto_switch import gates, update

PARENT = (1, 128)
LEAD, RIVAL = (2, 32), (2, 128)
TOP = (LEAD, RIVAL)
CALIBRATION_SIZES = (2887, 2893, 2897, 2903, 2909, 2917, 2927)
TEST_SIZES = (2889, 2891, 2895, 2899, 2901, 2905, 2907, 2911, 2913, 2915, 2919, 2921, 2923, 2925)
HORIZONS = (8_000, 24_000, 64_000, 128_000, 256_000, 512_000, 1_024_000)
SEEDS = (31301, 31307, 31313, 31319, 31321)
NEIGHBORS = 3
ARMS = ("incumbent_only", "optimistic_gate", "calibrated_ev_gate")


def read_calibration_value(calibration_dir: Path) -> dict:
    protocol = json.loads((calibration_dir / "protocol.json").read_text())
    if tuple(protocol["sizes"]) != CALIBRATION_SIZES:
        raise ValueError("calibration sizes do not match the frozen boundary experiment")
    probes = {(r["size"], r["seed"]): r for r in
              json.loads((calibration_dir / "probe_receipts.json").read_text())}
    confirmations = {}
    for row in json.loads((calibration_dir / "confirmations.json").read_text()):
        confirmations[row["size"], tuple(row["candidate"]), row["seed"]] = row["receipt"]

    by_size_horizon = {}
    for size in CALIBRATION_SIZES:
        for horizon in HORIZONS:
            paired_values = []
            paying = []
            for seed in protocol["seeds"]:
                probe = probes[size, seed]
                chosen = tuple(probe["decisions"][str(horizon)])
                lead = audit_outcome(confirmations[size, LEAD, seed], horizon)
                rival = audit_outcome(confirmations[size, RIVAL, seed], horizon)
                selected = audit_outcome(confirmations[size, chosen, seed], horizon)
                fee = probe["wall_s"]
                paired_values.append(selected - lead - fee)
                paying.append(rival - lead > fee)
            # Average seeds within a workload first. Distinct sizes, not replay
            # horizons or seeds, are the units in the local value estimator.
            by_size_horizon[size, horizon] = {
                "mean_net_value_s": stats.mean(paired_values),
                "paying_rate": stats.mean(paying),
                "seed_values_s": paired_values,
            }
    return by_size_horizon


def local_value(training: dict, size: int, horizon: int) -> tuple[float, list[int]]:
    nearest = sorted(CALIBRATION_SIZES, key=lambda n: (abs(n-size), n))[:NEIGHBORS]
    return stats.mean(training[n, horizon]["mean_net_value_s"] for n in nearest), nearest


def run(out: Path, arch: str, legacy_dir: Path, calibration_dir: Path) -> None:
    overlap = set(TEST_SIZES) & set(CALIBRATION_SIZES)
    if overlap or len(set(TEST_SIZES)) != len(TEST_SIZES):
        raise ValueError("test shapes must be unique and disjoint from calibration shapes")
    legacy_protocol = json.loads((legacy_dir / "protocol.json").read_text())
    calibration_protocol = json.loads((calibration_dir / "protocol.json").read_text())
    source = ROOT / "examples/performance_evolution/row_sum_probe.cu"
    source_hash = sha256_file(source)
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,pci.bus_id", "--format=csv,noheader"],
        text=True,
    ).strip()
    for name, protocol in (("legacy", legacy_protocol), ("value calibration", calibration_protocol)):
        expected_source = protocol.get("source_sha256")
        if protocol.get("gpu") != gpu or expected_source != source_hash:
            raise ValueError(f"{name} archive does not match this GPU/source")

    training = read_calibration_value(calibration_dir)
    legacy_cal = {
        (tuple(key[0]), tuple(key[1])): value
        for key, value in json.loads((legacy_dir / "calibration.json").read_text())
    }
    if set(MENU) - {PARENT} != {LEAD, RIVAL, (2, 256)}:
        raise ValueError("legacy menu changed; update the frozen comparison explicitly")

    out.mkdir(parents=True, exist_ok=False)
    binary = out.resolve() / "row_max"
    command = ["nvcc", "-O3", f"-arch={arch}", "-DROUTEINFRA_ROW_MAX", str(source), "-o", str(binary)]
    subprocess.run(command, check=True, timeout=90)
    _write_json(out / "protocol.json", {
        "schema": "routeinfra.cuda-switch-value-gate.v1",
        "gpu": gpu, "source_sha256": source_hash, "binary_sha256": sha256_file(binary),
        "runner_sha256": sha256_file(Path(__file__)), "compile": command,
        "legacy_archive": str(legacy_dir.resolve()),
        "legacy_calibration_sha256": sha256_file(legacy_dir / "calibration.json"),
        "value_calibration_archive": str(calibration_dir.resolve()),
        "value_calibration_sha256": sha256_file(calibration_dir / "audit.json"),
        "calibration_sizes": CALIBRATION_SIZES, "test_sizes": TEST_SIZES,
        "seeds": SEEDS, "horizons": HORIZONS, "parent": PARENT, "candidate_pair": TOP,
        "arms": ARMS, "neighbor_count": NEIGHBORS,
        "value_gate": "mean paired net value from the three nearest distinct calibration sizes; buy iff strictly positive",
        "legacy_gate": "original optimistic interval gate, with no positive lower-gain credit outside its calibration interval",
        "primary": "paired net value versus the measured lead after incremental confirmation and acquisition costs",
        "uncertainty_unit": "shape; seed and reuse rows are repeated measurements/scenarios",
        "probe_audit": "short receipts collected for all shapes to evaluate counterfactual gates; each policy is charged only when it would buy",
    })
    print("Policy and test shapes frozen; collecting shared short probes.", flush=True)

    plans = []
    plan_map = {}
    for size in TEST_SIZES:
        for horizon in HORIZONS:
            fs = {c: forecast(*legacy_cal[PARENT, c], size, horizon) for c in MENU if c != PARENT}
            top = tuple(sorted(fs, key=lambda c: (-point(fs[c]), c))[:2])
            if top != TOP:
                raise ValueError(f"legacy top-two changed at size={size}, horizon={horizon}: {top}")
            old_margin = gates(fs[top[0]], fs[top[1]], outside=True)["switch"]
            old_buy = point(fs[top[0]]) > 0 and old_margin > 0
            ev, neighbors = local_value(training, size, horizon)
            row = {"size": size, "reuse": horizon, "top": top,
                   "optimistic_margin_s": old_margin, "optimistic_buy": old_buy,
                   "estimated_ev_s": ev, "neighbor_shapes": neighbors,
                   "calibrated_ev_buy": ev > 0}
            plans.append(row)
            plan_map[size, horizon] = row
    _write_json(out / "frozen_plans.json", plans)

    order = [(size, seed) for size in TEST_SIZES for seed in SEEDS]
    random.Random(31300).shuffle(order)
    probes = {}
    for size, seed in order:
        probes[size, seed] = acquire(binary, size, TOP, seed + size, parent=PARENT)
    _write_json(out / "probe_receipts.json", [
        {"size": size, "seed": seed, **probe, "effects": list(probe["effects"].items())}
        for (size, seed), probe in sorted(probes.items())
    ])

    decisions = []
    for size in TEST_SIZES:
        for horizon in HORIZONS:
            plan = plan_map[size, horizon]
            for seed in SEEDS:
                selected = update("switch", PARENT, TOP, horizon, probes[size, seed])
                decisions.extend([
                    {"size": size, "reuse": horizon, "seed": seed, "arm": "incumbent_only",
                     "selected": LEAD, "bought": False},
                    {"size": size, "reuse": horizon, "seed": seed, "arm": "optimistic_gate",
                     "selected": selected if plan["optimistic_buy"] else LEAD,
                     "bought": plan["optimistic_buy"]},
                    {"size": size, "reuse": horizon, "seed": seed, "arm": "calibrated_ev_gate",
                     "selected": selected if plan["calibrated_ev_buy"] else LEAD,
                     "bought": plan["calibrated_ev_buy"]},
                ])
    _write_json(out / "frozen_decisions.json", decisions)
    print("All gate decisions frozen; collecting untouched full confirmations.", flush=True)

    confirmations = {}
    jobs = [(size, candidate, seed) for size in TEST_SIZES for candidate in TOP for seed in SEEDS]
    random.Random(31302).shuffle(jobs)
    for size, candidate, seed in jobs:
        confirmations[size, candidate, seed] = observe(
            binary, PARENT, candidate, (size,), FULL, size + seed + 23000
        )[0]
    _write_json(out / "confirmations.json", [
        {"size": size, "candidate": candidate, "seed": seed, "receipt": receipt}
        for (size, candidate, seed), receipt in sorted(confirmations.items())
    ])

    audit = []
    for d in decisions:
        size, horizon, seed = d["size"], d["reuse"], d["seed"]
        lead_net = audit_outcome(confirmations[size, LEAD, seed], horizon)
        rival_net = audit_outcome(confirmations[size, RIVAL, seed], horizon)
        selected_net = audit_outcome(confirmations[size, tuple(d["selected"]), seed], horizon)
        fee = probes[size, seed]["wall_s"] if d["bought"] else 0.0
        paying = rival_net - lead_net > probes[size, seed]["wall_s"]
        audit.append({
            **d, "acquisition_s_charged": fee,
            "incremental_net_s": selected_net - lead_net - fee,
            "paying_switch_opportunity": paying,
            "captured": paying and d["bought"] and tuple(d["selected"]) == RIVAL,
            "false_purchase": d["bought"] and not paying,
        })
    _write_json(out / "audit.json", audit)

    summary = {}
    for arm in ARMS:
        rows = [r for r in audit if r["arm"] == arm]
        by_shape = [stats.mean(r["incremental_net_s"] for r in rows if r["size"] == n)
                    for n in TEST_SIZES]
        summary[arm] = {
            "scenarios": len(rows),
            "probes_bought": sum(r["bought"] for r in rows),
            "paying_opportunities": sum(r["paying_switch_opportunity"] for r in rows),
            "captured": sum(r["captured"] for r in rows),
            "missed": sum(r["paying_switch_opportunity"] and not r["captured"] for r in rows),
            "false_purchases": sum(r["false_purchase"] for r in rows),
            "mean_incremental_ms": 1000 * stats.mean(r["incremental_net_s"] for r in rows),
            "mean_shape_incremental_ms": 1000 * stats.mean(by_shape),
        }
    summary["samples"] = {
        "probe": sum(len(row["samples"]) for row in probes.values()),
        "confirmation": len(confirmations) * 2 * FULL,
        "probe_outputs_correct": all(s["correct"] for r in probes.values() for s in r["samples"]),
        "confirmation_outputs_correct": all(
            s["correct"] for r in confirmations.values() for s in r["samples"]
        ),
    }
    _write_json(out / "summary.json", summary)
    print("Value-gate audit complete; report shape-clustered means, not replay rows as IID.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--arch", default="sm_120")
    args = parser.parse_args()
    run(args.output, args.arch, args.legacy, args.calibration)
