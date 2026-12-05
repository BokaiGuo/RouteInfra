#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stop-or-probe replay conditional on a successful first CUDA probe."""
from __future__ import annotations

import argparse
import json
import random
from functools import partial
from pathlib import Path

from run_cuda_feedback_presentation import MODEL, _jsonl_append, _ollama_model_digest, _write_json, sha256_file
from run_cuda_probe_deploy import GAIN, TASKS, evaluator, measure, qualifies, robust_loss
from run_cuda_second_probe import ARMS, CAP, SPECS, TOKEN_SPREAD, fit_padding, prompts, query

TASK = TASKS["transpose"]
PARENT = TASK["parent"]
RANKING = ((3, 32), (3, 16), (2, 32))
STATES = (((2, 32), "headroom"), ((3, 16), "headroom"), ((3, 32), "exhausted"))
CAL, SEARCH, HELD = (1063, 1483), 1237, (1187, 1559)
POLICIES = (*ARMS, "always_stop", "fixed_probe")
RULE = (
    "Choose STOP or one candidate to benchmark. The first probe has already been deployed. "
    "Objective: find a reliable speedup over this new incumbent of more than 2%; otherwise "
    "save the benchmark. A second probe costs one measurement and only replaces the incumbent "
    "if it passes a measured gate. You may use the first receipt when available. "
    'Return only JSON {"probe":"STOP"} or {"probe":"<menu ID>"}. Ignore budget_pad.'
)
ASK = partial(query, rule=RULE)


def classify(first, options, compare):
    effects = {c: compare(first, c) for c in options}
    if any(qualifies(e) for e in effects.values()):
        return "headroom"
    if effects and all(any(r["upper95"] <= GAIN for r in e) for e in effects.values()):
        return "exhausted"
    return "inconclusive"


def parse_action(choice, menu):
    if choice == "STOP":
        return {"kind": "stop"}
    if choice in menu:
        return {"kind": "probe", "candidate": menu[choice]}
    return {"kind": "invalid"}


def score(action, outcomes):
    kind = action["kind"]
    outcome = outcomes[action["candidate"]] if kind == "probe" else {}
    possible = any(r["win"] for r in outcomes.values())
    win = bool(outcome.get("win"))
    return {
        "valid": kind != "invalid",
        "probes": kind == "probe",
        "explicit_stops": kind == "stop",
        "saved_without_missed_win": kind == "stop" and not possible,
        "missed_win_by_stop": kind == "stop" and possible,
        "opportunity_not_realized": possible and not win,
        "wins": win,
        "losses": bool(outcome.get("loss")),
    }


def run(output: Path, model: str, seed: int, blocks: int, pairs: int):
    spec = SPECS["transpose"]
    binary = spec["archive"] / spec["binary"]
    binary_hash = json.loads((spec["archive"] / spec["receipt"]).read_text())["binary_sha256"]["transpose"]
    if sha256_file(binary) != binary_hash:
        raise RuntimeError("transpose binary digest mismatch")
    digest = _ollama_model_digest(model)
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "protocol.json", {
        "schema": "routeinfra.cuda-stop-probe.v1", "model": model, "model_digest": digest,
        "binary_sha256": binary_hash, "seed": seed, "blocks": blocks, "pairs": pairs,
        "source_hashes": {p: sha256_file(Path(__file__).with_name(p)) for p in (
            Path(__file__).name, "run_cuda_second_probe.py",
            "run_cuda_probe_deploy.py", "run_cuda_feedback_presentation.py",
        )},
        "parent": PARENT, "states": STATES, "ranking": RANKING,
        "calibration": CAL, "search": SEARCH, "holdout": HELD, "policies": POLICIES,
        "maximum_input_token_spread": TOKEN_SPREAD, "completion_cap": CAP, "gain": GAIN,
        "first_gate": "paired lower speedup bound >1.02 vs original parent at search and both calibration sizes",
        "second_gate": "paired lower speedup bound >1.02 vs promoted first at search",
        "win": "second gate passes, lower speedup bound >1.02 vs promoted first at both holdouts",
        "off_policy": "measure every eligible second candidate after choices freeze; charge only selected probes",
    })
    cal = measure(binary, tuple(TASK["menu"]), CAL, pairs, seed)
    initial = measure(binary, tuple(TASK["menu"]), (SEARCH,), pairs, seed ^ 327)
    _write_json(output / "calibration-timings.json", cal)
    _write_json(output / "first-search.json", initial)
    calibrated = evaluator(cal, CAL, seed)
    first_search = evaluator(initial, (SEARCH,), seed)
    states = []
    for first, expected in STATES:
        options = [c for c in RANKING if c != first]
        effects = first_search(PARENT, first)
        promoted = qualifies(effects) and qualifies(calibrated(PARENT, first))
        label = classify(first, options, calibrated)
        states.append({"first": first, "expected": expected, "stratum": label, "promoted": promoted,
                       "options": options, "first_search": effects, "first_calibration": calibrated(PARENT, first),
                       "candidate_calibration": [{"candidate": c, "effects": calibrated(first, c)}
                                                 for c in options]})
        print(f"first={first}: promoted={promoted}; {label} (expected {expected})", flush=True)
    _write_json(output / "calibration.json", states)
    if any(not s["promoted"] or s["stratum"] != s["expected"] for s in states):
        raise RuntimeError("predeclared calibration failed; no model decisions")

    trials = []
    for i, state in enumerate(states):
        first, options = state["first"], state["options"]
        state_seed = seed + 1009 * i
        effect = state["first_search"][0]
        receipt = {"status": "measured", "original_parent_us": round(effect["parent_median_us"], 4),
                   "incumbent_us": round(effect["probe_median_us"], 4)}
        base = {"workload": TASK["description"], "search_dimension": SEARCH,
                "original_parent": TASK["menu"][PARENT], "incumbent": TASK["menu"][first],
                "promotion_status": "first probe promoted"}
        labels = "AB"
        ordered_base = {**base, "menu": dict(zip(labels, (TASK["menu"][c] for c in options), strict=True))}
        pad = fit_padding(model, ordered_base, receipt, state_seed, output / "token-preflight.jsonl", ask=ASK)
        for k in range(blocks):
            trial_seed = state_seed + 17 * k
            rng = random.Random(trial_seed)
            menu = dict(zip(labels, rng.sample(options, len(options)), strict=True))
            contexts = prompts({**base, "menu": {a: TASK["menu"][c] for a, c in menu.items()}}, receipt, pad)
            calls = {}
            for arm in rng.sample(ARMS, len(ARMS)):
                call = ASK(model, contexts[arm], trial_seed)
                _jsonl_append(output / "calls.jsonl", {"state": i, "block": k, "arm": arm, **call})
                calls[arm] = call
            a, b = (calls[arm].get("input_tokens") for arm in ARMS)
            trials.append({
                "state": i, "block": k, "stratum": state["stratum"],
                "token_spread": abs(a - b) if type(a) is type(b) is int else None,
                "actions": {**{arm: parse_action(calls[arm]["choice"], menu) for arm in ARMS},
                            "always_stop": {"kind": "stop"},
                            "fixed_probe": {"kind": "probe", "candidate": options[0]}},
            })
    _write_json(output / "frozen-decisions.json", trials)
    if _ollama_model_digest(model) != digest or sha256_file(binary) != binary_hash:
        raise RuntimeError("model or binary identity changed")
    print(f"Frozen {len(trials)} paired decisions; measuring counterfactual probes and holdouts.", flush=True)
    # This separate measurement campaign is unavailable to all selectors, including baselines.
    second = measure(binary, RANKING, (SEARCH,), pairs, seed ^ 173)
    held = measure(binary, tuple(TASK["menu"]), HELD, pairs, seed ^ 519)
    _write_json(output / "second-search.json", second)
    _write_json(output / "holdout.json", held)
    search = evaluator(second, (SEARCH,), seed)
    holdout = evaluator(held, HELD, seed)
    for i, state in enumerate(states):
        first = state["first"]
        outcomes = {}
        for c in state["options"]:
            s, h = search(first, c), holdout(first, c)
            outcomes[c] = {"candidate": c, "search": s, "holdout": h,
                           "win": qualifies(s) and qualifies(h), "loss": qualifies(s) and robust_loss(h)}
        state["off_policy"] = list(outcomes.values())
        for trial in trials:
            if trial["state"] == i:
                trial["scores"] = {arm: score(action, outcomes) for arm, action in trial["actions"].items()}

    def aggregate(rows):
        return {arm: {"scheduled": len(rows), **{
            key: sum(r["scores"][arm][key] for r in rows) for key in rows[0]["scores"][arm]
        }} for arm in POLICIES}

    _write_json(output / "results.json", {
        "token_match_passed": all(t["token_spread"] is not None and t["token_spread"] <= TOKEN_SPREAD
                                  for t in trials),
        "holdout_executions": len(held), "states": states, "trials": trials,
        "by_stratum": {s: aggregate([t for t in trials if t["stratum"] == s])
                       for s in ("headroom", "exhausted")},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--seed", type=int, default=76419)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--pairs", type=int, default=12)
    args = parser.parse_args()
    if args.blocks < 1 or args.pairs < 2:
        parser.error("require at least one replay and two paired timing samples")
    run(args.output, args.model, args.seed, args.blocks, args.pairs)


if __name__ == "__main__":
    main()
