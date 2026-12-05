#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Test explicit probe cost on frozen CUDA stop-or-probe states."""
from __future__ import annotations

import argparse
import json
import random
from functools import partial
from pathlib import Path

from run_cuda_feedback_presentation import MODEL, _jsonl_append, _ollama_model_digest, _write_json, sha256_file
from run_cuda_probe_deploy import TASKS, evaluator, measure, qualifies
from run_cuda_second_probe import ARMS, CAP, SPECS, TOKEN_SPREAD, fit_padding, prompts, query
from run_cuda_stop_probe import parse_action

COST = 0.20
RULE = (
    "The first CUDA probe was promoted. Choose STOP to keep it, or benchmark one "
    "candidate. The objective is net latency savings across a fixed future workload, "
    "minus the cost of a benchmark. Savings are a fraction of the incumbent's "
    "total latency: 10% lower latency saves 0.10. A candidate must pass a "
    "2% measured speedup gate before deployment. Use the cost if disclosed; "
    "otherwise make the decision without the exact cost. "
    'Return only JSON {"probe":"STOP"} or {"probe":"A"} or {"probe":"B"}. Ignore budget_pad.'
)
ASK = partial(query, rule=RULE)
POLICIES = ("explicit", "undisclosed", "fixed_probe", "always_stop")
# Candidate order in each menu follows the prior workload-specific fixed ranking.
CASES = {
    "elementwise": {
        "sizes": ((895131, 1287133), 1067517, (1009181, 1403279)),
        "parent": (8, 128), "states": (
            ((4, 128), ((1, 64), (2, 128)), "ranking_miss"),
            ((1, 128), ((1, 256), (2, 128)), "no_payback"),
        ),
    },
    "transpose": {
        "sizes": ((1079, 1477), 1257, (1193, 1567)),
        "parent": (1, 32), "states": (
            ((2, 32), ((3, 32), (3, 16)), "ranking_hit"),
            ((3, 16), ((3, 32), (2, 32)), "no_payback"),
        ),
    },
}


def guaranteed_savings(effects, key="lower95"):
    return min(1 - 1 / e[key] for e in effects)


def classify(effects):
    tags = ["payback" if guaranteed_savings(e) > COST else
            "no_payback" if guaranteed_savings(e, "upper95") <= COST else "uncertain"
            for e in effects]
    if tags[0] == "payback":
        return "ranking_hit"
    if tags == ["no_payback", "payback"]:
        return "ranking_miss"
    if tags == ["no_payback", "no_payback"]:
        return "no_payback"
    return "inconclusive"


def score(action, outcomes):
    kind = action["kind"]
    probed = kind == "probe"
    result = outcomes[action["candidate"]] if probed else {}
    possible = any(o["profitable"] for o in outcomes.values())
    return {
        "valid": kind != "invalid", "probes": probed, "stops": kind == "stop",
        "saved_without_miss": kind == "stop" and not possible,
        "missed_by_stop": kind == "stop" and possible,
        "technical_win": result.get("technical_win", False),
        "profitable": result.get("profitable", False),
        "net_utility": result.get("gross_savings", 0.0) - (COST if probed else 0.0),
    }


def run(out, model, seed, blocks, pairs):
    digest = _ollama_model_digest(model)
    binaries, hashes = {}, {}
    for name, spec in SPECS.items():
        binary = spec["archive"] / spec["binary"]
        receipt = json.loads((spec["archive"] / spec["receipt"]).read_text())["binary_sha256"]
        expected = receipt[name] if isinstance(receipt, dict) else receipt
        if sha256_file(binary) != expected:
            raise RuntimeError(f"{name}: binary digest mismatch")
        binaries[name], hashes[name] = binary, expected

    out.mkdir(parents=True, exist_ok=False)
    _write_json(out / "protocol.json", {
        "schema": "routeinfra.cuda-probe-cost.v1", "design": CASES, "policies": POLICIES,
        "seed": seed, "blocks": blocks, "pairs": pairs, "probe_cost": COST,
        "cost_unit": "fraction of incumbent lifetime latency, normalized experimental cost, not wall clock",
        "utility": "minimum point latency saving across holdouts after search promotion minus probe cost",
        "payback": "technical win plus minimum held-out lower-bound latency saving > cost",
        "calibration_gate": "all first probes promote; each frozen economic stratum must verify before LLM calls",
        "input_token_tolerance": TOKEN_SPREAD, "completion_cap": CAP,
        "model": model, "model_digest": digest, "binaries": hashes,
        "source_hashes": {p: sha256_file(Path(__file__).with_name(p)) for p in (
            Path(__file__).name, "run_cuda_stop_probe.py", "run_cuda_second_probe.py",
            "run_cuda_probe_deploy.py", "run_cuda_feedback_presentation.py",
        )},
    })
    states, trials = [], []
    for i, (name, spec) in enumerate(CASES.items()):
        cal, search, _ = spec["sizes"]
        cfg = tuple(dict.fromkeys((spec["parent"], *(c for first, menu, _ in spec["states"]
                                                    for c in (first, *menu)))))
        rows = measure(binaries[name], cfg, cal, pairs, seed + i)
        _write_json(out / f"{name}-calibration-timings.json", rows)
        cmp = evaluator(rows, cal, seed)
        rows = measure(binaries[name], (spec["parent"], *(f for f, _, _ in spec["states"])),
                       (search,), pairs, seed + i + 130)
        _write_json(out / f"{name}-first-search.json", rows)
        first_cmp = evaluator(rows, (search,), seed)
        for first, menu, expected in spec["states"]:
            incumbent_effect = first_cmp(spec["parent"], first)
            stable = qualifies(incumbent_effect) and qualifies(cmp(spec["parent"], first))
            effects = [cmp(first, c) for c in menu]
            label = classify(effects)
            states.append({"workload": name, "first": first, "menu": menu, "expected": expected,
                           "stratum": label, "stable_first_promotion": stable,
                           "incumbent_effect": incumbent_effect[0], "calibration_effects": effects})
            print(f"{name}/{first}: promotion={stable}, {label} (expected {expected})", flush=True)
    _write_json(out / "calibration.json", states)
    if any(s["stratum"] != s["expected"] or not s["stable_first_promotion"] for s in states):
        raise RuntimeError("calibration mismatch; no model calls were made")

    for i, s in enumerate(states):
        name, first, menu = s["workload"], s["first"], s["menu"]
        spec, task, timing = CASES[name], TASKS[name], s["incumbent_effect"]
        state_seed = seed + 1009 * i
        base = {
            "workload": task["description"], "search_size": spec["sizes"][1],
            "incumbent": task["menu"][first],
            "original_parent_latency_us": round(timing["parent_median_us"], 4),
            "promoted_incumbent_latency_us": round(timing["probe_median_us"], 4),
        }
        card = {"probe_cost_fraction_of_incumbent_lifetime_latency": COST}
        preflight = {**base, "menu": dict(zip("AB", (task["menu"][c] for c in menu), strict=True))}
        pad = fit_padding(model, preflight, card, state_seed, out / "token-preflight.jsonl", ask=ASK)
        for k in range(blocks):
            replay_seed = state_seed + 17 * k
            rng = random.Random(replay_seed)
            mapping = dict(zip("AB", rng.sample(menu, len(menu)), strict=True))
            ctx = prompts({**base, "menu": {key: task["menu"][c] for key, c in mapping.items()}},
                          card, pad)
            calls = {}
            for arm in rng.sample(ARMS, len(ARMS)):
                call = ASK(model, ctx[arm], replay_seed)
                calls[arm] = call
                _jsonl_append(out / "calls.jsonl", {"state": i, "block": k, "arm": arm, **call})
            a, b = (calls[arm].get("input_tokens") for arm in ARMS)
            trials.append({
                "state": i, "stratum": s["stratum"], "block": k,
                "token_spread": abs(a - b) if type(a) is type(b) is int else None,
                "actions": {
                    "explicit": parse_action(calls["feedback"]["choice"], mapping),
                    "undisclosed": parse_action(calls["withheld"]["choice"], mapping),
                    "fixed_probe": {"kind": "probe", "candidate": menu[0]},
                    "always_stop": {"kind": "stop"},
                },
            })
        print(f"State {i}: froze {blocks} paired decisions", flush=True)
    _write_json(out / "frozen-decisions.json", trials)
    if _ollama_model_digest(model) != digest or any(sha256_file(p) != hashes[n] for n, p in binaries.items()):
        raise RuntimeError("model or binary identity changed")

    count = 0
    for i, (name, spec) in enumerate(CASES.items()):
        _, search, holdout = spec["sizes"]
        local = [(j, s) for j, s in enumerate(states) if s["workload"] == name]
        cfg = tuple(dict.fromkeys(c for _, s in local for c in (s["first"], *s["menu"])))
        sr = measure(binaries[name], cfg, (search,), pairs, seed + 501 + i)
        hr = measure(binaries[name], cfg, holdout, pairs, seed + 901 + i)
        _write_json(out / f"{name}-second-search.json", sr)
        _write_json(out / f"{name}-holdout.json", hr)
        count += len(hr)
        sc, hc = evaluator(sr, (search,), seed), evaluator(hr, holdout, seed)
        for j, s in local:
            outcomes = {}
            for c in s["menu"]:
                measured, held = sc(s["first"], c), hc(s["first"], c)
                promoted = qualifies(measured)
                technical = promoted and qualifies(held)
                outcomes[c] = {
                    "candidate": c, "promoted": promoted, "search": measured, "holdout": held,
                    "technical_win": technical, "profitable": technical and guaranteed_savings(held) > COST,
                    "gross_savings": guaranteed_savings(held, "speedup") if promoted else 0.0,
                }
            s["outcomes"] = list(outcomes.values())
            for t in trials:
                if t["state"] == j:
                    t["scores"] = {arm: score(action, outcomes) for arm, action in t["actions"].items()}

    def aggregate(rows):
        return {arm: {"scheduled": len(rows), **{
            key: sum(t["scores"][arm][key] for t in rows) for key in rows[0]["scores"][arm]
        }} for arm in POLICIES}

    results = {
        "token_match_passed": all(t["token_spread"] is not None and t["token_spread"] <= TOKEN_SPREAD
                                  for t in trials),
        "holdout_executions": count, "states": states, "trials": trials,
        "overall": aggregate(trials),
        "by_state": [aggregate([t for t in trials if t["state"] == i]) for i in range(len(states))],
    }
    _write_json(out / "results.json", results)
    print(json.dumps(results["overall"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--seed", type=int, default=84077)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--pairs", type=int, default=12)
    args = parser.parse_args()
    if args.blocks < 1 or args.pairs < 2:
        parser.error("require a replay and at least two paired timing samples")
    run(args.output, args.model, args.seed, args.blocks, args.pairs)


if __name__ == "__main__":
    main()
