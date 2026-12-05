#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Out-of-support test for a calibrated row-max candidate-switching gate."""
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
from run_cuda_switch_value_gate import (
    CALIBRATION_SIZES,
    HORIZONS,
    LEAD,
    NEIGHBORS,
    PARENT,
    RIVAL,
    local_value,
    read_calibration_value,
)
from run_cuda_veto_switch import gates, update

# This is one contiguous, previously unmeasured block beyond the calibration
# domain. Values were checked against all existing CUDA protocol shape lists.
TEST_SIZES = (3407, 3499, 3581, 3671, 3761, 3851, 3943)
SEEDS = (31411, 31417, 31421, 31427, 31433)
TOP = (LEAD, RIVAL)
ARMS = (
    "incumbent_only",
    "optimistic_gate",
    "raw_ev_extrapolation",
    "support_aware_ev_gate",
)


def loo_support_radius(sizes: tuple[int, ...]) -> tuple[int, dict[int, int]]:
    """Use the worst nearest-neighbor gap observed under leave-one-shape-out."""
    if len(set(sizes)) != len(sizes) or len(sizes) < 3:
        raise ValueError("support calibration requires at least three unique shapes")
    distances = {
        size: min(abs(size - other) for other in sizes if other != size)
        for size in sizes
    }
    return max(distances.values()), distances


def make_plan(size: int, horizon: int, training: dict, legacy_cal: dict,
              support_radius: int) -> dict:
    forecasts = {
        candidate: forecast(*legacy_cal[PARENT, candidate], size, horizon)
        for candidate in MENU if candidate != PARENT
    }
    top = tuple(sorted(forecasts, key=lambda c: (-point(forecasts[c]), c))[:2])
    if top != TOP:
        raise ValueError(
            f"legacy top-two changed at size={size}, reuse={horizon}: {top}"
        )
    optimistic_margin = gates(
        forecasts[top[0]], forecasts[top[1]], outside=True
    )["switch"]
    optimistic_buy = point(forecasts[top[0]]) > 0 and optimistic_margin > 0
    ev, neighbors = local_value(training, size, horizon)
    support_distance = min(abs(size - n) for n in CALIBRATION_SIZES)
    return {
        "size": size,
        "reuse": horizon,
        "top": top,
        "optimistic_margin_s": optimistic_margin,
        "optimistic_buy": optimistic_buy,
        "estimated_ev_s": ev,
        "neighbor_shapes": neighbors,
        "support_distance": support_distance,
        "support_radius": support_radius,
        "within_support": support_distance <= support_radius,
        "raw_ev_buy": ev > 0,
        "support_aware_buy": ev > 0 and support_distance <= support_radius,
    }


def run(out: Path, arch: str, legacy_dir: Path, calibration_dir: Path, *,
        test_sizes=TEST_SIZES, seeds=SEEDS, order_seed=31410,
        cohorts: dict[int, str] | None = None) -> None:
    if set(test_sizes) & set(CALIBRATION_SIZES) or len(set(test_sizes)) != len(test_sizes):
        raise ValueError("holdout shapes must be unique and disjoint from calibration")
    if cohorts is not None and set(cohorts) != set(test_sizes):
        raise ValueError("cohorts must cover every holdout shape")
    legacy_protocol = json.loads((legacy_dir / "protocol.json").read_text())
    calibration_protocol = json.loads((calibration_dir / "protocol.json").read_text())
    source = ROOT / "examples/performance_evolution/row_sum_probe.cu"
    source_hash = sha256_file(source)
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,pci.bus_id", "--format=csv,noheader"],
        text=True,
    ).strip()
    for name, protocol in (
        ("legacy", legacy_protocol),
        ("value calibration", calibration_protocol),
    ):
        if protocol.get("gpu") != gpu or protocol.get("source_sha256") != source_hash:
            raise ValueError(f"{name} archive does not match this GPU/source")

    training = read_calibration_value(calibration_dir)
    legacy_cal = {
        (tuple(key[0]), tuple(key[1])): value
        for key, value in json.loads(
            (legacy_dir / "calibration.json").read_text()
        )
    }
    support_radius, loo_distances = loo_support_radius(CALIBRATION_SIZES)
    if set(MENU) - {PARENT} != {LEAD, RIVAL, (2, 256)}:
        raise ValueError("legacy candidate menu changed")

    out.mkdir(parents=True, exist_ok=False)
    binary = out.resolve() / "row_max"
    command = [
        "nvcc", "-O3", f"-arch={arch}", "-DROUTEINFRA_ROW_MAX",
        str(source), "-o", str(binary),
    ]
    subprocess.run(command, check=True, timeout=90)
    plans = [
        make_plan(size, horizon, training, legacy_cal, support_radius)
        for size in test_sizes for horizon in HORIZONS
    ]
    plan_map = {(p["size"], p["reuse"]): p for p in plans}
    _write_json(out / "protocol.json", {
        "schema": "routeinfra.cuda-switch-support-shift.v1",
        "gpu": gpu,
        "source_sha256": source_hash,
        "binary_sha256": sha256_file(binary),
        "runner_sha256": sha256_file(Path(__file__)),
        "compile": command,
        "legacy_archive": str(legacy_dir.resolve()),
        "legacy_calibration_sha256": sha256_file(legacy_dir / "calibration.json"),
        "value_calibration_archive": str(calibration_dir.resolve()),
        "value_calibration_sha256": sha256_file(calibration_dir / "audit.json"),
        "calibration_sizes": CALIBRATION_SIZES,
        "test_sizes": test_sizes,
        "seeds": seeds,
        "order_seed": order_seed,
        "full_pairs": FULL,
        "cohorts": cohorts,
        "check_direct": (
            "separate randomized incumbent/rival confirmations; paired median latency difference, "
            "same legacy confirmation-cost difference and acquisition fee; no new promotion floor"
            if cohorts is not None else None
        ),
        "horizons": HORIZONS,
        "neighbors": NEIGHBORS,
        "loo_nearest_distances": loo_distances,
        "support_radius": support_radius,
        "support_rule": "buy only if estimated EV > 0 and nearest calibration shape distance <= max calibration leave-one-shape-out nearest distance",
        "arms": ARMS,
        "decision_unit": "shape x reuse horizon; seeds are repeated measurements",
        "probe_audit": "short probes are acquired for each test shape/seed for shared counterfactual scoring; charge only when an arm buys",
        "primary": "paired net value relative to measured lead after acquisition fee",
    })
    _write_json(out / "frozen_plans.json", plans)
    print("Support rule and all test decisions frozen; collecting shared probes.", flush=True)

    order = [(size, seed) for size in test_sizes for seed in seeds]
    random.Random(order_seed).shuffle(order)
    probes = {
        (size, seed): acquire(binary, size, TOP, seed + size, parent=PARENT)
        for size, seed in order
    }
    _write_json(out / "probe_receipts.json", [
        {"size": size, "seed": seed, **probe, "effects": list(probe["effects"].items())}
        for (size, seed), probe in sorted(probes.items())
    ])

    decisions = []
    for size in test_sizes:
        for horizon in HORIZONS:
            plan = plan_map[size, horizon]
            for seed in seeds:
                measured_choice = update("switch", PARENT, TOP, horizon, probes[size, seed])
                buy_map = {
                    "incumbent_only": False,
                    "optimistic_gate": plan["optimistic_buy"],
                    "raw_ev_extrapolation": plan["raw_ev_buy"],
                    "support_aware_ev_gate": plan["support_aware_buy"],
                }
                for arm in ARMS:
                    bought = buy_map[arm]
                    decisions.append({
                        "size": size,
                        "reuse": horizon,
                        "seed": seed,
                        "arm": arm,
                        "selected": measured_choice if bought else LEAD,
                        "bought": bought,
                    })
    _write_json(out / "frozen_decisions.json", decisions)
    print("Decisions frozen; collecting independent full confirmations.", flush=True)

    jobs = [
        (size, candidate, seed)
        for size in test_sizes for candidate in TOP for seed in seeds
    ]
    if cohorts is not None:
        jobs.extend((size, None, seed) for size in test_sizes for seed in seeds)
    random.Random(order_seed + 2).shuffle(jobs)
    confirmations = {}
    direct = {}
    for size, candidate, seed in jobs:
        if candidate is None:
            direct[size, seed] = observe(binary, LEAD, RIVAL, (size,), FULL, size + seed + 71000)[0]
        else:
            confirmations[size, candidate, seed] = observe(
                binary, PARENT, candidate, (size,), FULL, size + seed + 31000
            )[0]
    _write_json(out / "confirmations.json", [
        {"size": size, "candidate": candidate, "seed": seed, "receipt": receipt}
        for (size, candidate, seed), receipt in sorted(confirmations.items())
    ])
    if direct:
        _write_json(out / "direct_confirmations.json", [
            {"size": size, "seed": seed, "receipt": receipt}
            for (size, seed), receipt in sorted(direct.items())
        ])

    audit = []
    for decision in decisions:
        size, horizon, seed = (
            decision["size"], decision["reuse"], decision["seed"]
        )
        lead = audit_outcome(confirmations[size, LEAD, seed], horizon)
        rival = audit_outcome(confirmations[size, RIVAL, seed], horizon)
        selected = audit_outcome(
            confirmations[size, tuple(decision["selected"]), seed], horizon
        )
        fee = probes[size, seed]["wall_s"] if decision["bought"] else 0.0
        probe_fee = probes[size, seed]["wall_s"]
        paying = rival - lead > probe_fee
        audit.append({
            **decision,
            "acquisition_s_charged": fee,
            "incremental_net_s": selected - lead - fee,
            "paying_switch_opportunity": paying,
            "captured": (
                paying and decision["bought"]
                and tuple(decision["selected"]) == RIVAL
            ),
            "false_purchase": decision["bought"] and not paying,
        })
    _write_json(out / "audit.json", audit)

    summary = {}
    for arm in ARMS:
        rows = [r for r in audit if r["arm"] == arm]
        per_shape = [
            stats.mean(r["incremental_net_s"] for r in rows if r["size"] == size)
        for size in test_sizes
        ]
        summary[arm] = {
            "scenarios": len(rows),
            "probes_bought": sum(r["bought"] for r in rows),
            "paying_opportunities": sum(r["paying_switch_opportunity"] for r in rows),
            "captured": sum(r["captured"] for r in rows),
            "missed": sum(
                r["paying_switch_opportunity"] and not r["captured"] for r in rows
            ),
            "false_purchases": sum(r["false_purchase"] for r in rows),
            "mean_incremental_ms": 1000 * stats.mean(
                r["incremental_net_s"] for r in rows
            ),
            "mean_shape_incremental_ms": 1000 * stats.mean(per_shape),
        }
    summary["support"] = {
        "radius": support_radius,
        "test_shapes_inside": sum(
            min(abs(size - n) for n in CALIBRATION_SIZES) <= support_radius
            for size in test_sizes
        ),
        "test_shapes_total": len(test_sizes),
        "raw_ev_positive_decisions": sum(p["raw_ev_buy"] for p in plans),
        "supported_ev_positive_decisions": sum(p["support_aware_buy"] for p in plans),
    }
    summary["samples"] = {
        "probe": sum(len(row["samples"]) for row in probes.values()),
        "confirmation": len(confirmations) * 2 * FULL,
        "probe_outputs_correct": all(
            sample["correct"]
            for receipt in probes.values() for sample in receipt["samples"]
        ),
        "confirmation_outputs_correct": all(
            sample["correct"]
            for receipt in confirmations.values() for sample in receipt["samples"]
        ),
    }
    if direct:
        summary["samples"]["direct_confirmation"] = sum(len(r["samples"]) for r in direct.values())
        summary["samples"]["direct_outputs_correct"] = all(
            s["correct"] for r in direct.values() for s in r["samples"]
        )
    _write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--arch", default="sm_120")
    args = parser.parse_args()
    run(args.output, args.arch, args.legacy, args.calibration)
