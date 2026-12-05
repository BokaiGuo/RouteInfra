#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare sources of information at the CUDA confirmation payback boundary."""
from __future__ import annotations

import argparse
import json
import random
import statistics
import subprocess
import time
from pathlib import Path

from run_cuda_feedback_presentation import MODEL, ROOT, _ollama_model_digest, _write_json, sha256_file
from run_cuda_precall_screen import audit_outcome, observe
from run_cuda_probe_deploy import GAIN, TASKS, query
from run_cuda_resident_probe import STATES

BUDGET_S = 0.50
SHORT_PAIRS, FULL_PAIRS = 3, 12
DESIGN = {
    "unpadded": {"sizes": ((1197, 1199), (1645, 1647)), "reuse": (10_000, 20_000, 35_000)},
    "padded16": {"sizes": ((1211, 1213), (1659, 1661)), "reuse": (50_000, 80_000, 120_000)},
}
ARMS = ("prior_only", "ask_model", "short_probe")


def card(rows, target, reuse):
    nearest = min(rows, key=lambda r: abs(target - r["effect"]["size"]))
    effect = nearest["effect"]
    gross = (effect["parent_median_us"] - effect["probe_median_us"]) * reuse / 1e6
    # Approximate size dependence of host copy and check cost, using the
    # nearest prior, not any held benchmark or its latency.
    cost = nearest["wall_s"] * (target / effect["size"]) ** 2
    return {"prior_size": effect["size"], "speedup": effect["speedup"],
            "lower95": effect["lower95"], "upper95": effect["upper95"],
            "gross_s": gross, "estimated_confirmation_s": cost, "projected_net_s": gross - cost}


def choose_prior(cards):
    eligible = [c for c, row in cards.items()
                if row["lower95"] > GAIN and row["projected_net_s"] > 0]
    return min(eligible, key=lambda c: (-cards[c]["projected_net_s"], c), default=None)


def choose_short(row, reuse, full_cost_s):
    e = row["effect"]
    saving = e["parent_median_us"] - e["probe_median_us"]
    return e["lower95"] > GAIN and saving * reuse / 1e6 > full_cost_s


def with_budget(candidate, wall_s, fallback, *, valid=True):
    if not valid or wall_s > BUDGET_S:
        return fallback
    return candidate


def score(selected, cost_s, outcomes, reuse):
    values = {c: audit_outcome(row, reuse) for c, row in outcomes.items()}
    oracle = max(0.0, *values.values())
    gross = values[selected] if selected is not None else 0.0
    return {"confirmation_net_s": gross, "net_s": gross - cost_s,
            "opportunity": oracle > 0, "missed": oracle > 0 and gross <= 0,
            "unprofitable_confirmation": selected is not None and gross <= 0,
            "regret_s": oracle - gross + cost_s, "oracle_net_s": oracle}


def run(out, archive, binary, model):
    protocol = json.loads((archive / "protocol.json").read_text())
    gpu = subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,driver_version,pci.bus_id", "--format=csv,noheader",
    ], text=True).strip()
    if (sha256_file(binary), gpu) != (protocol["binary_sha256"], protocol["gpu"]):
        raise ValueError("binary/GPU does not match calibration receipts")
    prior_path = archive / "receipts.json"
    priors = {s: {tuple(c): rows for c, rows in v}
              for s, v in json.loads(prior_path.read_text()).items()}
    menu = TASKS["transpose"]["menu"]
    out.mkdir(parents=True, exist_ok=False)
    _write_json(out / "protocol.json", {
        "schema": "routeinfra.cuda-boundary-information.v1", "design": DESIGN, "arms": ARMS,
        "short_pairs": SHORT_PAIRS, "full_pairs": FULL_PAIRS, "budget_s": BUDGET_S,
        "gpu": gpu, "binary_sha256": protocol["binary_sha256"], "prior_sha256": sha256_file(prior_path),
        "runner_sha256": sha256_file(Path(__file__)), "query_sha256": sha256_file(Path(__file__).with_name("run_cuda_probe_deploy.py")),
        "model": model, "model_digest": _ollama_model_digest(model), "seed_base": 901,
        "budget_type": "common result-acceptance deadline, retrospective not cancellation; charge all observed time",
        "cost_scope": "warm model HTTP plus steady-state CUDA campaign wall; startup and historical receipt collection excluded",
        "audit": "full confirmations measured after all actions; common oracle pays actual full confirmation cost",
    })
    warm = query(model, "purchase", {"instruction": "Warm-up only. No candidates. Stop."}, 900)
    _write_json(out / "warmup.json", warm)
    decisions = []
    rng = random.Random(901)
    for state, parent in STATES.items():
        options = {f"{c[0]}-{c[1]}": c for c in menu if c != parent}
        if set(options.values()) != set(priors[state]):
            raise ValueError("calibration menu incomplete")
        for n_short, n_full in DESIGN[state]["sizes"]:
            for reuse in DESIGN[state]["reuse"]:
                seed = 901 + len(decisions)
                cards = {c: card(rows, n_full, reuse) for c, rows in priors[state].items()}
                base = choose_prior(cards)
                # The candidate is fixed from receipts, even when the prior-only
                # arm would stop. No held evidence or model reply can select it.
                nominee = min(cards, key=lambda c: (-cards[c]["projected_net_s"], c))
                board = {k: {"configuration": menu[c], **cards[c]} for k, c in options.items()}
                acquired = {}
                order = list(ARMS[1:])
                rng.shuffle(order)
                for arm in order:
                    if arm == "ask_model":
                        start = time.perf_counter()
                        record = query(model, "purchase", {
                            "task": TASKS["transpose"]["description"], "parent": menu[parent],
                            "target_size": n_full, "reuse": reuse, "prior_receipts": board,
                            "units": "gross_s and estimated_confirmation_s both in seconds",
                        }, seed)
                        elapsed = time.perf_counter() - start
                        answer = record["response"]
                        valid = answer == "stop" or answer in options
                        acquired[arm] = {"record": record, "cost_s": elapsed, "valid": valid,
                                         "selected": with_budget(options.get(answer), elapsed, base, valid=valid)}
                    else:
                        sample = observe(binary, parent, nominee, (n_short,), SHORT_PAIRS, seed)[0]
                        cost = sample["wall_s"]
                        choice = nominee if choose_short(
                            sample, reuse, cards[nominee]["estimated_confirmation_s"],
                        ) else None
                        acquired[arm] = {"receipt": sample, "cost_s": cost, "nominee": nominee,
                                         "selected": with_budget(choice, cost, base)}
                decisions.append({"state": state, "size": n_full, "short_size": n_short, "reuse": reuse,
                                  "seed": seed, "order": order, "cards": board, "arms": {
                                      "prior_only": {"selected": base, "cost_s": 0.0}, **acquired}})
    _write_json(out / "frozen_decisions.json", decisions)
    print("Decisions frozen; running full CUDA audit on untouched confirmation dimensions.", flush=True)
    outcomes = {}
    for i, (state, parent) in enumerate(STATES.items()):
        sizes = tuple(n for _, n in DESIGN[state]["sizes"])
        outcomes[state] = {}
        for j, c in enumerate(sorted(priors[state])):
            for row in observe(binary, parent, c, sizes, FULL_PAIRS, 3001 + i * 100 + j * 10):
                outcomes[state].setdefault(row["effect"]["size"], {})[c] = row
    _write_json(out / "holdout.json", {
        s: {n: list(v.items()) for n, v in sizes.items()} for s, sizes in outcomes.items()})
    audit = []
    for d in decisions:
        for arm, run_arm in d["arms"].items():
            selected, cost = run_arm["selected"], run_arm["cost_s"]
            audit.append({"arm": arm, "state": d["state"], "size": d["size"], "reuse": d["reuse"],
                          "selected": selected, "cost_s": cost, "over_budget": cost > BUDGET_S,
                          **score(selected, cost, outcomes[d["state"]][d["size"]], d["reuse"])})
    _write_json(out / "audit.json", audit)
    _write_json(out / "summary.json", {
        arm: {"median_acquisition_s": statistics.median(r["cost_s"] for r in rows),
              "mean_net_s": statistics.mean(r["net_s"] for r in rows),
              "missed": sum(r["missed"] for r in rows), "opportunities": sum(r["opportunity"] for r in rows),
              "unprofitable": sum(r["unprofitable_confirmation"] for r in rows),
              "confirmations": sum(r["selected"] is not None for r in rows),
              "over_budget": sum(r["over_budget"] for r in rows)}
        for arm in ARMS if (rows := [r for r in audit if r["arm"] == arm])
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--model", default=MODEL)
    cli.add_argument("--archive", type=Path, default=ROOT / "benchmark_results/cuda-precall-screen-20261204")
    cli.add_argument("--binary", type=Path, default=ROOT / "benchmark_results/cuda-resident-control-20261204/transpose")
    args = cli.parse_args()
    run(args.output, args.archive, args.binary, args.model)
