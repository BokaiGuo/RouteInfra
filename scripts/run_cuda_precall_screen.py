#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Replay receipt-first dispatch against always asking the local model."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from run_cuda_feedback_presentation import MODEL, ROOT, _ollama_model_digest, _write_json, sha256_file
from run_cuda_probe_deploy import GAIN, TASKS, query
from run_cuda_resident_probe import CALIBRATION, HORIZONS, HOLDOUT, STATES, matched

AUDIT_SIZES = (1171, 1601)
SEEDS = (411, 577, 881)
MASKS = ("complete", "hide_padded32", "empty")
ARMS = ("always_call", "screen_stop", "receipt_first")


def estimate(rows: list[dict], reuse: int) -> dict:
    costs = [r["wall_s"] for r in rows]
    effects = [r["effect"] for r in rows]
    lower = min(e["parent_median_us"] * (1 - 1/e["lower95"]) for e in effects)
    upper = max(e["parent_median_us"] * (1 - 1/e["upper95"]) for e in effects)
    floor = reuse * lower / 1e6 - max(costs)
    ceiling = reuse * upper / 1e6 - min(costs)
    return {
        "lower_net_s": floor, "upper_net_s": ceiling,
        "qualified": all(e["lower95"] > GAIN for e in effects) and floor > 0,
        "ruled_out": all(e["upper95"] <= GAIN for e in effects) or ceiling <= 0,
    }


def screen(menu: tuple, visible: dict, reuse: int, arm: str) -> dict:
    estimates = {candidate: estimate(rows, reuse) for candidate, rows in visible.items() if rows}
    if arm != "always_call" and all(estimates.get(c, {}).get("ruled_out") for c in menu):
        return {"action": "stop", "candidate": None}
    qualified = [c for c in menu if estimates.get(c, {}).get("qualified")]
    if arm == "receipt_first" and qualified:
        return {"action": "receipt_probe",
                "candidate": min(qualified, key=lambda c: (-estimates[c]["lower_net_s"], c))}
    return {"action": "call", "candidate": None}


def observe(binary, parent, candidate, sizes, pairs, seed):
    return [matched(binary, parent, candidate, n, pairs, seed + i, ("resident",))["resident"]
            for i, n in enumerate(sizes)]


def audit_outcome(row, reuse):
    effect = row["effect"]
    promoted = effect["lower95"] > GAIN
    gross = (effect["parent_median_us"] - effect["probe_median_us"]) * reuse / 1e6 if promoted else 0
    return gross - row["wall_s"]


def run(out: Path, llm_prior: Path, fixed_prior: Path, model: str):
    binary = fixed_prior.resolve() / "transpose"
    gpu = subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,driver_version,pci.bus_id", "--format=csv,noheader",
    ], text=True).strip()
    binary_hash = sha256_file(binary)
    source = ROOT / "examples/performance_evolution/transpose_probe.cu"
    source_hash = sha256_file(source)
    menu = TASKS["transpose"]["menu"]
    assert not set(AUDIT_SIZES) & (set(CALIBRATION) | set(HOLDOUT))
    receipts = {state: {} for state in STATES}
    origin = {}
    for directory in (llm_prior.resolve(), fixed_prior.resolve()):
        protocol = json.loads((directory / "protocol.json").read_text())
        if (protocol["gpu"], protocol["source_sha256"],
            protocol["calibration"], protocol["pairs"], protocol["states"]) != (
                gpu, source_hash, list(CALIBRATION), 12,
                {k: list(v) for k, v in STATES.items()}):
            raise ValueError(f"prior does not match benchmark context: {directory}")
        proposals = json.loads((directory / "proposals.json").read_text())
        historical = json.loads((directory / "calibration.json").read_text())
        origin[str(directory)] = {
            name: sha256_file(directory / name)
            for name in ("protocol.json", "calibration.json", "proposals.json")
        }
        if protocol["binary_sha256"] != binary_hash:
            origin[str(directory)]["disposition"] = "binary mismatch; do not import timings"
            continue
        origin[str(directory)]["disposition"] = "reuse calibration"
        for state, parent in STATES.items():
            candidate = tuple(proposals[state]["selected"] or ())
            if candidate not in menu or candidate == parent:
                raise ValueError(f"invalid archived candidate for {state}")
            rows = [r["resident"] for r in historical[state]]
            if tuple(r["effect"]["size"] for r in rows) != CALIBRATION or any(
                len(r["samples"]) != 24 or any(
                    not sample["correct"] or tuple(sample["config"]) not in (candidate, parent)
                    or sample["size"] != r["effect"]["size"] for sample in r["samples"]
                ) for r in rows
            ):
                raise ValueError(f"invalid archived timings for {state}")
            receipts[state][candidate] = rows

    out.mkdir(parents=True, exist_ok=False)
    _write_json(out / "protocol.json", {
        "schema": "routeinfra.cuda-precall-screen.v1", "gpu": gpu, "binary_sha256": binary_hash,
        "runner_sha256": sha256_file(Path(__file__)), "model": model, "model_digest": _ollama_model_digest(model),
        "origins": origin, "calibration_sizes": CALIBRATION, "audit_sizes": AUDIT_SIZES,
        "masks": MASKS, "seeds": SEEDS, "horizons": HORIZONS, "arms": ARMS, "pairs": 12,
        "probe_budget": "one candidate per replay; same model response shared across calling arms",
        "cost_scope": "marginal decision only; does not charge prior collection, node startup or model residency",
        "stop_rule": "every candidate has a visible receipt and optimistic projected outcome fails",
    })
    plans, calls, views = [], {}, {}
    for index, (state, parent) in enumerate(STATES.items()):
        candidates = tuple(c for c in menu if c != parent)
        for j, candidate in enumerate(candidates):
            if candidate not in receipts[state]:
                receipts[state][candidate] = observe(binary, parent, candidate, CALIBRATION, 12, 100 + index*10 + j)
        for mask in MASKS:
            visible = {c: rs for c, rs in receipts[state].items()
                       if mask == "complete" or (mask == "hide_padded32" and c != (3, 32))}
            views[state, mask] = visible
            for reuse in HORIZONS:
                for arm in ARMS:
                    plans.append({"state": state, "mask": mask, "reuse": reuse, "arm": arm,
                                  **screen(candidates, visible, reuse, arm)})
    _write_json(out / "receipts.json", {state: [(c, rs) for c, rs in v.items()] for state, v in receipts.items()})
    _write_json(out / "frozen_plans.json", plans)

    for state, parent in STATES.items():
        options = {f"{c[0]}-{c[1]}": c for c in menu if c != parent}
        calls[state] = {}
        for seed in SEEDS:
            start = time.perf_counter()
            record = query(model, "probe", {
                "task": TASKS["transpose"]["description"], "incumbent": menu[parent],
                "menu": {key: menu[c] for key, c in options.items()},
            }, seed)
            calls[state][seed] = {"wall_s": time.perf_counter() - start,
                                  "candidate": options.get(record["response"]), "record": record}
    _write_json(out / "calls.json", calls)
    print("Pre-call actions and model replies frozen; measuring new held sizes.", flush=True)

    outcomes = {}
    for i, (state, parent) in enumerate(STATES.items()):
        outcomes[state] = {c: observe(binary, parent, c, AUDIT_SIZES, 12, 200 + i*10 + j)
                           for j, c in enumerate(menu) if c != parent}
    _write_json(out / "holdout.json", {state: [(c, rs) for c, rs in v.items()] for state, v in outcomes.items()})
    audit = []
    for plan in plans:
        state, reuse, action = plan["state"], plan["reuse"], plan["action"]
        for seed in SEEDS:
            call = calls[state][seed]
            # Same post-proposal filter in every calling arm.
            proposed = call["candidate"]
            prior = views[state, plan["mask"]].get(proposed)
            baseline_candidate = None if prior and estimate(prior, reuse)["ruled_out"] else proposed
            selected = baseline_candidate if action == "call" else plan["candidate"]
            for i, size in enumerate(AUDIT_SIZES):
                values = {c: audit_outcome(rows[i], reuse) for c, rows in outcomes[state].items()}
                net = values.get(selected, 0)
                model_s = call["wall_s"] if action == "call" else 0
                baseline = values.get(baseline_candidate, 0)
                oracle = max(0, *values.values())
                audit.append({
                    **plan, "seed": seed, "size": size, "selected": selected,
                    "call": action == "call", "probe": selected is not None,
                    "net_before_model_s": net, "net_s": net - model_s,
                    "always_call_net_s": baseline - call["wall_s"],
                    "missed_menu_opportunity": oracle > 0 and net <= 0,
                    "menu_oracle_net_s": oracle, "lost_always_call_profit": baseline > 0 and net <= 0,
                })
    _write_json(out / "audit.json", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--llm-prior", type=Path, default=ROOT / "benchmark_results/cuda-resident-llm-20261204")
    parser.add_argument("--fixed-prior", type=Path, default=ROOT / "benchmark_results/cuda-resident-control-20261204")
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    run(args.output, args.llm_prior, args.fixed_prior, args.model)
