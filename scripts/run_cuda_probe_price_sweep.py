#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Paired price sensitivity and measured latency break-even for CUDA probes."""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path

from run_cuda_feedback_presentation import (
    MODEL, ROOT, _jsonl_append, _ollama_model_digest, _write_json, sha256_file,
)
from run_cuda_probe_cost import ASK, guaranteed_savings
from run_cuda_probe_deploy import TASKS, evaluator, measure, qualifies
from run_cuda_second_probe import CAP, SPECS
from run_cuda_stop_probe import parse_action

PRICES = (5, 20, 60)
ARCHIVE = ROOT / "benchmark_results/cuda-probe-cost-20261203"


def break_even(wall_seconds, saved_us):
    """First whole reuse count with strictly positive serial latency savings."""
    return math.floor(wall_seconds * 1e6 / saved_us) + 1 if saved_us > 0 else None


def evaluate_action(action, outcomes, price, model_seconds):
    probe = action["kind"] == "probe"
    entry = outcomes[action["candidate"]] if probe else {}
    profitable = entry.get("guaranteed_fraction", 0) > price
    available = any(o["guaranteed_fraction"] > price for o in outcomes.values())
    saved_us = entry.get("conservative_saved_us", 0)
    wall = entry.get("benchmark_seconds", 0)
    return {
        "probe": probe, "stop": action["kind"] == "stop", "invalid": action["kind"] == "invalid",
        "profitable": profitable, "missed_by_stop": available and action["kind"] == "stop",
        "safe_stop": not available and action["kind"] == "stop",
        "net_fraction": entry.get("point_fraction", 0) - (price if probe else 0),
        "benchmark_seconds": wall,
        "benchmark_only_break_even_calls": break_even(wall, saved_us),
        "with_model_break_even_calls": break_even(wall + model_seconds, saved_us),
    }


def run(out: Path, model: str, blocks: int, pairs: int, seed: int):
    previous = json.loads((ARCHIVE / "protocol.json").read_text())
    states = json.loads((ARCHIVE / "calibration.json").read_text())
    digest = _ollama_model_digest(model)
    binaries = {n: SPECS[n]["archive"] / SPECS[n]["binary"] for n in previous["design"]}
    for n, p in binaries.items():
        if sha256_file(p) != previous["binaries"][n]:
            raise RuntimeError(f"{n}: archived binary mismatch")
    out.mkdir(parents=True, exist_ok=False)
    _write_json(out / "protocol.json", {
        "schema": "routeinfra.cuda-probe-price-sweep.v1", "prices_percent": PRICES,
        "blocks": blocks, "pairs": pairs, "seed": seed, "model": model, "model_digest": digest,
        "source_sha256": {name: sha256_file(ARCHIVE / name) for name in (
            "protocol.json", "calibration.json",
        )},
        "runner_sha256": sha256_file(Path(__file__)), "binaries": previous["binaries"],
        "intervention": "same first receipt and menu, randomized order, vary only disclosed price",
        "token_match_max": 0,
        "benchmark_wall_scope": "one serial incumbent/challenger campaign including process startup and validation",
        "break_even": "serial non-overlap, per-call savings from minimum held-out lower-bound estimate",
        "holdouts": "fresh executions at previously used evaluator-only dimensions",
    })
    trials = []
    for i, s in enumerate(states):
        name = s["workload"]
        _, search, _ = previous["design"][name]["sizes"]
        desc = TASKS[name]
        effect = s["incumbent_effect"]
        for k in range(blocks):
            block_seed = seed + i * 1009 + k * 17
            rng = random.Random(block_seed)
            menu = dict(zip("AB", map(tuple, rng.sample(s["menu"], 2)), strict=True))
            base = {
                "workload": desc["description"], "search_size": search,
                "incumbent": desc["menu"][tuple(s["first"])],
                "original_parent_latency_us": round(effect["parent_median_us"], 4),
                "promoted_incumbent_latency_us": round(effect["probe_median_us"], 4),
                "menu": {a: desc["menu"][c] for a, c in menu.items()},
            }
            trials_by_price = {}
            for p in rng.sample(PRICES, len(PRICES)):
                prompt = {**base, "first_probe_result": {
                    "probe_cost_fraction_of_incumbent_lifetime_latency": p / 100,
                }}
                # Same decimal width for 0.05, 0.20 and 0.60 using JSON strings.
                prompt["first_probe_result"]["probe_cost_fraction_of_incumbent_lifetime_latency"] = f"{p / 100:.2f}"
                start = time.perf_counter()
                call = ASK(model, prompt, block_seed, cap=CAP)
                elapsed = time.perf_counter() - start
                row = {"state": i, "block": k, "price_percent": p, "model_seconds": elapsed,
                       "action": parse_action(call["choice"], menu), "input_tokens": call.get("input_tokens")}
                _jsonl_append(out / "calls.jsonl", {**row, "call": call})
                trials_by_price[p] = row
                trials.append(row)
            counts = [trials_by_price[p]["input_tokens"] for p in PRICES]
            for row in trials_by_price.values():
                row["matched"] = all(type(n) is int and n > 0 for n in counts) and len(set(counts)) == 1
        print(f"State {i}: {blocks} matched-design price triplets frozen", flush=True)
    _write_json(out / "frozen.json", trials)
    if _ollama_model_digest(model) != digest or any(
        sha256_file(p) != previous["binaries"][n] for n, p in binaries.items()
    ):
        raise RuntimeError("model or binary identity changed")
    evaluated = []
    holdout_count = 0
    for name, binary in binaries.items():
        _, search, held = previous["design"][name]["sizes"]
        subset = [(i, s) for i, s in enumerate(states) if s["workload"] == name]
        configs = tuple(dict.fromkeys(tuple(c) for _, s in subset for c in [s["first"], *s["menu"]]))
        hr = measure(binary, configs, tuple(held), pairs, seed ^ 511)
        _write_json(out / f"{name}-holdout.json", hr)
        holdout_count += len(hr)
        hc = evaluator(hr, tuple(held), seed)
        for i, s in subset:
            first = tuple(s["first"])
            outcomes = {}
            for j, candidate in enumerate(map(tuple, s["menu"])):
                start = time.perf_counter()
                sr = measure(binary, (first, candidate), (search,), pairs, seed + 31 * i + j)
                wall = time.perf_counter() - start
                _jsonl_append(out / "benchmark-campaigns.jsonl", {
                    "state": i, "candidate": candidate, "seconds": wall, "rows": sr,
                })
                sc = evaluator(sr, (search,), seed)
                h = hc(first, candidate)
                promoted = qualifies(sc(first, candidate))
                verified = promoted and qualifies(h)
                conservative_us = min(r["parent_median_us"] * (1 - 1 / r["lower95"]) for r in h)
                outcomes[candidate] = {
                    "candidate": candidate, "benchmark_seconds": wall, "holdout": h,
                    "promoted": promoted, "verified": verified,
                    "guaranteed_fraction": guaranteed_savings(h) if verified else 0,
                    "point_fraction": guaranteed_savings(h, "speedup") if promoted else 0,
                    "conservative_saved_us": conservative_us if verified else 0,
                    "benchmark_only_break_even_calls": break_even(wall, conservative_us) if verified else None,
                }
            evaluated.append({"state": i, "workload": name, "outcomes": list(outcomes.values())})
            for row in trials:
                if row["state"] == i:
                    row["score"] = evaluate_action(row["action"], outcomes, row["price_percent"] / 100,
                                                   row["model_seconds"])
    by_price = {}
    for p in PRICES:
        rows = [t for t in trials if t["price_percent"] == p]
        by_price[p] = {
            **{k: sum(t["score"][k] for t in rows) for k in (
                "probe", "stop", "invalid", "profitable", "missed_by_stop", "safe_stop",
            )},
            "scheduled": len(rows),
            "median_model_seconds": statistics.median(t["model_seconds"] for t in rows),
            "mean_net_fraction": statistics.mean(t["score"]["net_fraction"] for t in rows),
        }
    triplets = [{t["price_percent"]: t["action"]["kind"] for t in trials
                 if t["state"] == i and t["block"] == k} for i in range(len(states)) for k in range(blocks)]
    _write_json(out / "results.json", {
        "by_price": by_price, "matched_triplets": sum(t["matched"] for t in trials) // len(PRICES),
        "triplets": len(triplets), "holdout_executions": holdout_count,
        "nonmonotone_probe_triplets": sum(
            any(p[a] == "stop" and p[b] == "probe" for a, b in zip(PRICES, PRICES[1:]))
            for p in triplets if "invalid" not in p.values()
        ),
        "states": evaluated, "trials": trials,
    })
    print(json.dumps(by_price, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=761204)
    args = parser.parse_args()
    if args.blocks < 1 or args.pairs < 2:
        parser.error("require at least one replay and two paired timing samples")
    run(args.output, args.model, args.blocks, args.pairs, args.seed)


if __name__ == "__main__":
    main()
