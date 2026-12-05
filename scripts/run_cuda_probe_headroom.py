#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stratify second-probe replay by independently measured residual headroom."""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

from run_cuda_feedback_presentation import (
    MODEL, _jsonl_append, _ollama_model_digest, _write_json, sha256_file,
)
from run_cuda_probe_deploy import GAIN, TASKS, evaluator, measure, qualifies, robust_loss
from run_cuda_second_probe import (
    ARMS, CAP, SPECS, TOKEN_SPREAD, deploy, eligible, evaluate_choice, fit_padding, prompts, query,
)

POLICIES = (*ARMS, "heuristic")
DESIGN = {
    "elementwise": {
        "calibration": (884117, 1269019), "search": 1050181, "holdout": (987163, 1382191),
        "states": (((2, 128), "headroom"), ((1, 256), "exhausted")),
        "ranking": ((1, 128), (1, 256), (1, 64), (2, 128), (4, 128)),
    },
    "transpose": {
        "calibration": (1051, 1511), "search": 1229, "holdout": (1171, 1543),
        "states": (((1, 32), "headroom"), ((3, 32), "exhausted")),
        "ranking": ((3, 32), (3, 16), (2, 32), (1, 32)),
    },
}


def stratify(parent, incumbent, options, compare) -> dict:
    candidates = []
    for option in options:
        gain = compare(incumbent, option)
        candidates.append({
            "candidate": option, "against_incumbent": gain,
            "clears_parent": qualifies(compare(parent, option)),
            "confirmed": qualifies(gain) and qualifies(compare(parent, option)),
            "ruled_out": any(e["upper95"] <= GAIN for e in gain),
        })
    label = ("headroom" if any(c["confirmed"] for c in candidates) else
             "exhausted" if candidates and all(c["ruled_out"] for c in candidates) else "inconclusive")
    return {"stratum": label, "incumbent": incumbent, "candidates": candidates}


def pick_fixed(options, ranking):
    available = set(options)
    return next(c for c in ranking if c in available)


def summarize(trials: list[dict]) -> dict:
    def group(rows):
        return {
            "pairs": len(rows),
            "changed_choice": sum(r["choices"]["feedback"] != r["choices"]["withheld"] for r in rows),
            "feedback_only_win": sum(r["scores"]["feedback"]["incremental_win"]
                                     and not r["scores"]["withheld"]["incremental_win"] for r in rows),
            "withheld_only_win": sum(r["scores"]["withheld"]["incremental_win"]
                                     and not r["scores"]["feedback"]["incremental_win"] for r in rows),
            "arms": {a: {
                "wins": sum(r["scores"][a]["incremental_win"] for r in rows),
                "losses": sum(r["scores"][a]["incremental_loss"] for r in rows),
                "valid": sum(r["scores"][a]["valid"] for r in rows),
                "mean_speedup_vs_first": statistics.mean(
                    statistics.geometric_mean(e["speedup"] for e in r["scores"][a]["incremental_effects"])
                    for r in rows
                ),
            } for a in POLICIES},
        }

    return {
        "token_match_passed": all(r["token_spread"] is not None and r["token_spread"] <= TOKEN_SPREAD
                                  for r in trials),
        "by_stratum": {s: group([r for r in trials if r["stratum"] == s])
                       for s in ("headroom", "exhausted")},
        "by_state": {f"{name}-{s}": group([
            r for r in trials if r["cell"] == name and r["stratum"] == s
        ]) for name in DESIGN for s in ("headroom", "exhausted")},
        "trials": trials,
    }


def run(out: Path, model: str, seed: int, blocks: int, pairs: int) -> None:
    out.mkdir(parents=True, exist_ok=False)
    digest = _ollama_model_digest(model)
    binaries, hashes = {}, {}
    for name, spec in SPECS.items():
        binaries[name] = spec["archive"] / spec["binary"]
        expected = json.loads((spec["archive"] / spec["receipt"]).read_text())["binary_sha256"]
        hashes[name] = expected[name] if isinstance(expected, dict) else expected
        if sha256_file(binaries[name]) != hashes[name]:
            raise RuntimeError(f"{name}: binary digest mismatch")
    _write_json(out / "protocol.json", {
        "schema": "routeinfra.cuda-residual-headroom.v1", "design": DESIGN,
        "initial_parents": {n: s["parent"] for n, s in SPECS.items()},
        "candidate_menus": {n: s["configs"] for n, s in SPECS.items()},
        "model": model, "model_digest": digest, "sha256": hashes,
        "runner_sha256": sha256_file(Path(__file__)),
        "dependencies_sha256": {name: sha256_file(Path(__file__).with_name(name)) for name in (
            "run_cuda_second_probe.py", "run_cuda_probe_deploy.py", "run_cuda_feedback_presentation.py",
        )},
        "seed": seed, "blocks": blocks, "pairs": pairs, "arms": POLICIES,
        "gain": GAIN, "completion_token_cap": CAP, "token_spread_max": TOKEN_SPREAD,
        "classification": "first-only deploy from search; require same first-only on both calibration sizes",
        "headroom": "one candidate clears parent and first-only baseline on both calibration sizes",
        "exhausted": "every candidate's upper bound vs first-only is <= 1.02 at >= 1 calibration size",
        "primary": "same gate in all arms; lower paired speedup bound > 1.02 vs first-only at both holdouts",
        "budget": "shared first receipt, one additional candidate per arm, cache identical measurements",
    })
    first_data, strata = {}, {}
    for i, (name, spec) in enumerate(SPECS.items()):
        d, parent, binary = DESIGN[name], spec["parent"], binaries[name]
        task_seed = seed + 997 * i
        first_data[name] = measure(binary, (parent, *(f for f, _ in d["states"])),
                                   (d["search"],), pairs, task_seed)
        cal = measure(binary, spec["configs"], d["calibration"], pairs, task_seed ^ 127)
        _write_json(out / f"{name}-first-search.json", first_data[name])
        _write_json(out / f"{name}-calibration-timings.json", cal)
        search = evaluator(first_data[name], (d["search"],), task_seed)
        compare = evaluator(cal, d["calibration"], task_seed)
        for first, expected in d["states"]:
            incumbent = deploy(parent, (first,), search)
            row = stratify(parent, incumbent, eligible(spec, first), compare)
            row["expected"] = expected
            row["stable_first_only"] = all(
                deploy(parent, (first,), evaluator(cal, (n,), task_seed)) == incumbent
                for n in d["calibration"]
            )
            strata[name, first] = row
            print(f"{name}/{first}: incumbent={incumbent}, {row['stratum']}, "
                  f"stable={row['stable_first_only']}", flush=True)
    _write_json(out / "calibration.json", [
        {"cell": n, "first": f, **r} for (n, f), r in strata.items()
    ])
    if any(r["stratum"] != r["expected"] or not r["stable_first_only"] for r in strata.values()):
        raise RuntimeError("predeclared calibration gate failed; no model decisions were made")

    trials = []
    for i, (name, first) in enumerate(strata):
        spec, d = SPECS[name], DESIGN[name]
        parent = spec["parent"]
        menu = TASKS[name]["menu"]
        options = eligible(spec, first)
        state_seed = seed + 1009 * i
        compare = evaluator(first_data[name], (d["search"],), state_seed)
        effect = compare(parent, first)[0]
        receipt = {
            "status": "measured", "correct": True,
            "verdict": "clear win" if qualifies([effect]) else
                       "clear loss" if robust_loss([effect]) else "no clear win",
            "parent_us": round(effect["parent_median_us"], 4),
            "first_probe_us": round(effect["probe_median_us"], 4),
        }
        base = {"workload": TASKS[name]["description"], "search_dimension": d["search"],
                "parent": menu[parent], "first_probe": menu[first]}
        labels = "ABCDEFGHIJKL"[:len(options)]
        preflight = {**base, "menu": dict(zip(labels, (menu[c] for c in options), strict=True))}
        pad = fit_padding(model, preflight, receipt, state_seed, out / "token-preflight.jsonl")
        for k in range(blocks):
            trial_seed = state_seed + 17 * k
            rng = random.Random(trial_seed)
            mapping = dict(zip(labels, rng.sample(options, len(options)), strict=True))
            ctx = prompts({**base, "menu": {a: menu[c] for a, c in mapping.items()}}, receipt, pad)
            calls = {}
            for arm in rng.sample(ARMS, len(ARMS)):
                call = query(model, ctx[arm], trial_seed)
                _jsonl_append(out / "calls.jsonl", {"cell": name, "first": first, "block": k,
                                                   "arm": arm, **call})
                calls[arm] = call
            counts = [calls[arm].get("input_tokens") for arm in ARMS]
            trials.append({
                "cell": name, "block": k, "first": first, "stratum": strata[name, first]["stratum"],
                "token_spread": abs(counts[0] - counts[1]) if all(type(n) is int for n in counts) else None,
                "choices": {**{a: mapping.get(calls[a]["choice"]) for a in ARMS},
                            "heuristic": pick_fixed(options, d["ranking"])},
            })
        print(f"{name}/{first}: froze {blocks} matched pairs and fixed-heuristic actions.", flush=True)
    _write_json(out / "frozen-decisions.json", trials)
    if _ollama_model_digest(model) != digest or any(
        sha256_file(path) != hashes[name] for name, path in binaries.items()
    ):
        raise RuntimeError("model or binary identity changed")
    for i, (name, spec) in enumerate(SPECS.items()):
        d, parent, binary = DESIGN[name], spec["parent"], binaries[name]
        selected = [r for r in trials if r["cell"] == name]
        task_seed = seed + 50101 + i
        initial = evaluator(first_data[name], (d["search"],), task_seed)
        cache = {f: initial for f, _ in d["states"]}
        keys = {c for r in selected for c in r["choices"].values() if c is not None}
        for j, c in enumerate(sorted(keys - cache.keys())):
            rows = measure(binary, (parent, c), (d["search"],), pairs, task_seed + 19 * j)
            _jsonl_append(out / "second-search.jsonl", {"cell": name, "probe": c, "rows": rows})
            cache[c] = evaluator(rows, (d["search"],), task_seed)
        rows = measure(binary, spec["configs"], d["holdout"], pairs, task_seed ^ 941)
        _write_json(out / f"{name}-holdout.json", rows)
        held = evaluator(rows, d["holdout"], task_seed)
        for r in selected:
            r["scores"] = {a: evaluate_choice(parent, r["first"], c,
                                              lambda p, c: cache[c](p, c), held)
                           for a, c in r["choices"].items()}
    _write_json(out / "results.json", summarize(trials))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--pairs", type=int, default=12)
    args = parser.parse_args()
    if args.blocks < 1 or args.pairs < 2:
        parser.error("require at least one decision block and two timing pairs")
    run(args.output, args.model, args.seed, args.blocks, args.pairs)


if __name__ == "__main__":
    main()
