#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Replay one second-probe decision with or without the shared first receipt."""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import urllib.request
from pathlib import Path

from run_cuda_feedback_presentation import (
    DEFAULT_SOURCE, MODEL, ROOT, SERVER, _jsonl_append, _ollama_model_digest,
    _parse_model_json, _write_json, sha256_file,
)
from run_cuda_probe_deploy import GAIN, TASKS, evaluator, measure, qualifies, robust_loss

ARMS = ("feedback", "withheld")
CAP = 64
TOKEN_SPREAD = 4
SPECS = {
    "elementwise": {
        "parent": (2, 64), "first": ((2, 128), (1, 256)),
        "configs": ((2, 64), (2, 128), (1, 256), (1, 128), (1, 64), (4, 128)),
        "calibration": (875057, 1256939), "search": 1032013, "holdout": (979663, 1361881),
        "archive": DEFAULT_SOURCE, "binary": "mapping_factorial", "receipt": "experiment.json",
    },
    "transpose": {
        "parent": (3, 16), "first": ((1, 32), (2, 32)),
        "configs": tuple(TASKS["transpose"]["menu"]),
        "calibration": (1037, 1499), "search": 1213, "holdout": (1163, 1531),
        "archive": ROOT / "benchmark_results/cuda-probe-deploy-20261203",
        "binary": "transpose", "receipt": "protocol.json",
    },
}
RULE = (
    "You have one remaining CUDA benchmark. Choose exactly one unmeasured menu ID "
    "to maximize the best speed obtainable after two probes. The parent may remain "
    "deployed. If actual first-probe feedback is available, use it without assuming "
    "it generalizes. Reply using only JSON with key probe and one menu ID as its "
    "value. Ignore budget_pad."
)


def query(model: str, prompt: dict, seed: int, cap: int = CAP, *, rule: str = RULE) -> dict:
    body = {
        "model": model, "stream": False, "format": "json",
        "options": {"seed": seed, "temperature": 0.25, "num_predict": cap, "num_ctx": 4096},
        "messages": [
            {"role": "system", "content": rule},
            {"role": "user", "content": json.dumps(prompt, separators=(",", ":"))},
        ],
    }
    result: dict = {"request": body, "choice": None}
    try:
        request = urllib.request.Request(
            f"{SERVER}/api/chat", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=120) as stream:
            reply = json.load(stream)
        raw = reply["message"]["content"]
        tokens = reply.get("eval_count")
        result.update(raw=raw, input_tokens=reply.get("prompt_eval_count"), output_tokens=tokens,
                      done_reason=reply.get("done_reason"))
        if cap != 1 and reply.get("done_reason") == "stop" and type(tokens) is int and 0 < tokens <= cap:
            value = _parse_model_json(raw)
            if set(value) == {"probe"} and isinstance(value["probe"], str):
                result["choice"] = value["probe"]
    except (OSError, KeyError, ValueError, TypeError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def eligible(spec: dict, first: tuple) -> list[tuple]:
    return [c for c in spec["configs"] if c not in (spec["parent"], first)]


def mixed_menu(spec: dict, first: tuple, compare) -> dict:
    choices = [(c, compare(spec["parent"], c)) for c in eligible(spec, first)]
    wins = [c for c, timing in choices if qualifies(timing)]
    losses = [c for c, timing in choices if all(r["upper95"] < 1 / GAIN for r in timing)]
    return {"winners": wins, "losers": losses, "passed": bool(wins and losses),
            "effects": [{"config": c, "timings": e} for c, e in choices]}


def prompts(base: dict, receipt: dict, pad: dict) -> dict:
    return {
        arm: {**base, "first_probe_result": receipt if arm == "feedback" else {"status": "withheld"},
              "budget_pad": " x" * pad[arm]}
        for arm in ARMS
    }


def fit_padding(model: str, base: dict, receipt: dict, seed: int, path: Path, *, ask=query) -> dict:
    pad = dict.fromkeys(ARMS, 0)
    for _ in range(5):
        last_pad = pad.copy()
        counts = {}
        for arm, prompt in prompts(base, receipt, pad).items():
            call = ask(model, prompt, seed, cap=1)
            _jsonl_append(path, {"arm": arm, "pad": pad[arm], **call})
            count = call.get("input_tokens")
            if "error" in call or type(count) is not int or count <= 0:
                raise RuntimeError("token preflight did not produce a valid count")
            counts[arm] = count
        if len(set(counts.values())) == 1:
            return pad
        for arm in ARMS:
            pad[arm] += max(counts.values()) - counts[arm]
    if max(counts.values()) - min(counts.values()) > TOKEN_SPREAD:
        raise RuntimeError("token preflight could not meet frozen tolerance")
    return last_pad


def deploy(parent: tuple, choices: tuple, compare) -> tuple:
    winner, best = parent, 1.0
    for c in choices:
        if c is not None:
            effects = compare(parent, c)
            if qualifies(effects) and effects[0]["speedup"] > best:
                winner, best = c, effects[0]["speedup"]
    return winner


def evaluate_choice(parent: tuple, first: tuple, second: tuple | None, search, held) -> dict:
    baseline = deploy(parent, (first,), search)
    actual = deploy(parent, (first, second), search)
    incremental = held(baseline, actual)
    return {
        "valid": second is not None,
        "second_beats_parent": second is not None and qualifies(held(parent, second)),
        "first_only_deploy": baseline, "two_probe_deploy": actual,
        "incremental_win": qualifies(incremental),
        "incremental_loss": robust_loss(incremental),
        "deployed_beats_parent": qualifies(held(parent, actual)),
        "deploy_speedup": math.exp(statistics.mean(
            math.log(x["speedup"]) for x in held(parent, actual)
        )),
        "incremental_effects": incremental,
    }


def run(args) -> None:
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    digest = _ollama_model_digest(args.model)
    binaries = {}
    hashes = {}
    for name, spec in SPECS.items():
        binary = spec["archive"] / spec["binary"]
        expected = json.loads((spec["archive"] / spec["receipt"]).read_text())["binary_sha256"]
        if name == "transpose":
            expected = expected[name]
        if sha256_file(binary) != expected:
            raise RuntimeError(f"{name}: CUDA digest mismatch")
        binaries[name], hashes[name] = binary, expected
    _write_json(out / "protocol.json", {
        "schema": "routeinfra.cuda-second-probe.v1",
        "model": args.model, "model_digest": digest, "binary_sha256": hashes,
        "runner_sha256": sha256_file(Path(__file__)),
        "measurement_runner_sha256": sha256_file(Path(__file__).with_name("run_cuda_probe_deploy.py")),
        "seed": args.seed, "blocks_per_state": args.blocks, "pairs": args.pairs,
        "states": {n: {k: v for k, v in s.items() if k != "archive"} for n, s in SPECS.items()},
        "arms": ARMS, "one_call_per_arm": True, "first_probe": "fixed and shared by arms",
        "completion_cap": CAP, "maximum_input_token_spread": TOKEN_SPREAD,
        "calibration": "each second menu needs a proven winner and loser on both calibration sizes",
        "primary": "two-probe gated deployment beats first-only gated deployment by >2% at both holdouts",
        "deployment": "select fastest eligible search probe; otherwise retain parent",
        "invalid_choice": "no second probe, retain first-only result, count in denominator",
    })
    search_rows = {}
    print("Calibrating fixed states on dimensions excluded from prompts and holdouts.", flush=True)
    for i, (name, spec) in enumerate(SPECS.items()):
        seed = args.seed + 1009 * i
        rows = measure(binaries[name], spec["configs"], spec["calibration"], args.pairs, seed)
        _write_json(out / f"{name}-calibration-timings.json", rows)
        compare = evaluator(rows, spec["calibration"], seed)
        states = [{"first": first, **mixed_menu(spec, first, compare)} for first in spec["first"]]
        _write_json(out / f"{name}-calibration.json", states)
        if not all(row["passed"] for row in states):
            raise RuntimeError(f"{name}: mixed-menu gate failed; no model decisions")
        rows = measure(binaries[name], (spec["parent"], *spec["first"]),
                       (spec["search"],), args.pairs, seed ^ 0xCA)
        search_rows[name] = rows
        _write_json(out / f"{name}-first-search.json", rows)
        print(f"{name}: all second-probe menus contain calibrated winners and losers.", flush=True)

    trials = []
    for i, (name, spec) in enumerate(SPECS.items()):
        menu = TASKS[name]["menu"]
        parent = spec["parent"]
        search = evaluator(search_rows[name], (spec["search"],), args.seed)
        for j, first in enumerate(spec["first"]):
            options = eligible(spec, first)
            state_seed = args.seed + 1009 * i + 127 * j
            effect = search(parent, first)[0]
            receipt = {"status": "measured", "correct": True, "verdict": (
                "clear win" if qualifies([effect]) else "clear loss" if robust_loss([effect]) else "no clear win"
            ), "parent_us": round(effect["parent_median_us"], 4),
                "first_probe_us": round(effect["probe_median_us"], 4)}
            base = {"workload": TASKS[name]["description"], "search_dimension": spec["search"],
                    "parent": menu[parent], "first_probe": menu[first]}
            labels = "ABCDEFGHIJKL"[:len(options)]
            preflight = {**base, "menu": dict(zip(labels, (menu[c] for c in options), strict=True))}
            pad = fit_padding(args.model, preflight, receipt, state_seed, out / "token-preflight.jsonl")
            for k in range(args.blocks):
                seed = state_seed + 17 * k
                rng = random.Random(seed)
                mapped = dict(zip(labels, rng.sample(options, len(options)), strict=True))
                contexts = prompts({**base, "menu": {a: menu[c] for a, c in mapped.items()}}, receipt, pad)
                calls = {}
                for arm in rng.sample(ARMS, len(ARMS)):
                    call = query(args.model, contexts[arm], seed)
                    _jsonl_append(out / "calls.jsonl", {"cell": name, "state": j, "block": k,
                                                       "arm": arm, **call})
                    calls[arm] = call
                counts = [calls[arm].get("input_tokens") for arm in ARMS]
                spread = abs(counts[0] - counts[1]) if all(type(n) is int for n in counts) else None
                trials.append({"cell": name, "state": j, "block": k, "first": first,
                               "first_verdict": receipt["verdict"], "token_spread": spread,
                               "choices": {a: mapped.get(calls[a]["choice"]) for a in ARMS}})
            print(f"{name}, first={first} ({receipt['verdict']}): {args.blocks} paired choices frozen.",
                  flush=True)
    _write_json(out / "frozen-decisions.json", trials)
    if _ollama_model_digest(args.model) != digest or any(
        sha256_file(path) != hashes[name] for name, path in binaries.items()
    ):
        raise RuntimeError("model or kernel identity changed")

    for i, (name, spec) in enumerate(SPECS.items()):
        cache = {}
        keys = {c for r in trials if r["cell"] == name for c in r["choices"].values() if c is not None}
        keys.update(spec["first"])
        seed = args.seed + 50021 + i
        for c in sorted(keys):
            if c in spec["first"]:
                cache[c] = evaluator(search_rows[name], (spec["search"],), seed)
                continue
            rows = measure(binaries[name], (spec["parent"], c), (spec["search"],),
                           args.pairs, seed + 7 * c[0] + c[1])
            _jsonl_append(out / "second-search.jsonl", {"cell": name, "probe": c, "rows": rows})
            cache[c] = evaluator(rows, (spec["search"],), seed)
        rows = measure(binaries[name], spec["configs"], spec["holdout"], args.pairs, seed ^ 0xDE)
        _write_json(out / f"{name}-holdout.json", rows)
        held = evaluator(rows, spec["holdout"], seed)
        for trial in trials:
            if trial["cell"] != name:
                continue
            trial["scores"] = {
                arm: evaluate_choice(spec["parent"], trial["first"], trial["choices"][arm],
                                     lambda p, c: cache[c](p, c), held)
                for arm in ARMS
            }
    _write_json(out / "results.json", summarize(trials))


def summarize(trials: list[dict]) -> dict:
    metrics = ("valid", "second_beats_parent", "incremental_win", "incremental_loss",
               "deployed_beats_parent")

    def aggregate(rows: list[dict]) -> dict:
        paired = [tuple(row["scores"][a]["incremental_win"] for a in ARMS) for row in rows]
        return {
            "scheduled_per_arm": len(rows),
            "changed_choice": sum(r["choices"]["feedback"] != r["choices"]["withheld"] for r in rows),
            "feedback_only_win": paired.count((True, False)),
            "withheld_only_win": paired.count((False, True)),
            "arms": {
                arm: {**{m: sum(r["scores"][arm][m] for r in rows) for m in metrics},
                      "mean_deploy_speedup": statistics.mean(
                          r["scores"][arm]["deploy_speedup"] for r in rows
                      )}
                for arm in ARMS
            },
        }

    return {
        "token_match_passed": all(r["token_spread"] is not None and r["token_spread"] <= TOKEN_SPREAD
                                  for r in trials),
        "overall": aggregate(trials),
        "by_cell": {name: aggregate([r for r in trials if r["cell"] == name]) for name in SPECS},
        "by_state": {f"{name}-{state}": aggregate([
            r for r in trials if r["cell"] == name and r["state"] == state
        ]) for name in SPECS for state in range(len(SPECS[name]["first"]))},
        "trials": trials,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--pairs", type=int, default=12)
    args = parser.parse_args()
    if args.blocks < 1 or args.pairs < 2:
        parser.error("require at least one decision block and two timing pairs")
    run(args)


if __name__ == "__main__":
    main()
