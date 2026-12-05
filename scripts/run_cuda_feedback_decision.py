#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Paired CUDA feedback-decision replay with a budget-matched retry control."""
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import statistics as stats
import time
import urllib.request
from functools import lru_cache
from pathlib import Path
from typing import Any

from run_cuda_feedback_presentation import (
    CONFIGS, DEFAULT_SOURCE, LOCAL_CONTROL, MODEL, PARENT, PROBE, SEARCH_SIZE, SERVER,
    _bootstrap_mean_ci, _choose_hidden_sizes, _config_name, _evaluate_surface, _jsonl_append,
    _ollama_model_digest, _parse_model_json, _write_json, load_evidence, sha256_bytes, sha256_file,
)

ARMS = ("no_feedback_retry", "timing", "raw_ncu", "diagnosis")
SUPPORTED = (PARENT, LOCAL_CONTROL, PROBE)
KEYS = ("probe_vs_parent", "probe_vs_local")
CAP = 96
TOKEN_SPREAD = 4
GAIN = 1.02
RULE = (
    "Choose the mapping you would deploy for minimum latency on unseen sizes; retaining the "
    "parent is allowed. Return JSON only, writing probe_vs_parent and probe_vs_local first "
    "(faster/slower for measured comparisons, unknown if withheld), then choice (one menu ID). "
    "Compare the probe to each designated reference separately. Use only supplied facts for "
    "readback; an unmeasured mapping may still be chosen. Ignore budget_pad."
)


def feedback_cards(samples: dict, profiles: dict) -> tuple[dict, dict]:
    parent, control, probe = (stats.median(samples[_config_name(c)]) for c in SUPPORTED)
    truth = {key: "faster" if probe < ref else "slower" if probe > ref else "equal"
             for key, ref in zip(KEYS, (parent, control), strict=True)}
    if "equal" in truth.values():
        raise ValueError("the readback schema requires two non-tied comparisons")
    common = {
        "n": SEARCH_SIZE, "median_latency_us": {
            "parent": round(parent, 4), "local_control": round(control, 4), "probe": round(probe, 4),
        },
        "computed_probe_comparisons": truth,
    }
    raw = {**common, "ncu_at_search_size": profiles}
    return {
        "no_feedback_retry": {"status": "all measurements withheld"},
        "timing": common,
        "raw_ncu": raw,
        "diagnosis": {
            **raw, "interpretation": (
                "The local contrast changes only items per thread. The comparison with the "
                "decision parent changes items per thread and threads per block. Do not transfer "
                "the local result to a different block size or unseen input size. Counter changes "
                "are associations, not an intervention on occupancy or bandwidth."
            ),
        },
    }, truth


def context(order: list[tuple[int, int]]) -> dict:
    menu = {chr(65 + i): _config_name(c) for i, c in enumerate(order)}
    reverse = {name: label for label, name in menu.items()}
    return {
        "kernel": "uint32 elementwise output[i] = input[i] * 3 + 1 (mod 2^32)",
        "menu": menu,
        **{key: reverse[_config_name(c)] for key, c in zip(
            ("parent", "local_control", "probe"), SUPPORTED, strict=True,
        )},
    }


def query(model: str, prompt: dict, seed: int, *, cap: int = CAP) -> dict[str, Any]:
    body = {
        "model": model, "format": "json", "stream": False,
        "options": {"seed": seed, "temperature": 0.25, "num_predict": cap, "num_ctx": 8192},
        "messages": [
            {"role": "system", "content": RULE},
            {"role": "user", "content": json.dumps(prompt, separators=(",", ":"))},
        ],
    }
    payload = json.dumps(body).encode()
    record: dict[str, Any] = {"request": body, "request_sha256": sha256_bytes(payload)}
    start = time.monotonic()
    try:
        request = urllib.request.Request(
            f"{SERVER}/api/chat", data=payload, headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=120) as stream:
            reply = json.load(stream)
        record.update(
            input_tokens=reply.get("prompt_eval_count"), output_tokens=reply.get("eval_count"),
            done_reason=reply.get("done_reason"), raw=reply["message"]["content"],
        )
        if cap != 1:
            record["response"] = _parse_model_json(record["raw"])
    except (OSError, KeyError, TypeError, ValueError) as exc:
        record["failure"] = f"{type(exc).__name__}: {exc}"
    record["seconds"] = time.monotonic() - start
    return record


def read_call(call: dict, menu: dict, truth: dict) -> dict:
    value = call.get("response") or {}
    tokens = call.get("output_tokens")
    complete = call.get("done_reason") == "stop" and type(tokens) is int and 0 < tokens <= CAP
    choice = value.get("choice")
    return {
        "mapping": menu.get(choice) if complete and isinstance(choice, str) else None,
        "readback": {key: complete and value.get(key) == truth[key] for key in KEYS},
    }


def post_prompt(base: dict, choice: str, card: dict, pad: int) -> dict:
    return {**base, "previous_choice": choice, "feedback": card, "budget_pad": " x" * pad}


def fit_padding(model: str, cards: dict, output: Path, seed: int) -> dict:
    """Preflight only: at most one output token per call, no complete proposals."""
    base = context(list(CONFIGS))

    def count(arm: str, pad: int) -> int:
        call = query(model, post_prompt(base, "A", cards[arm], pad), seed, cap=1)
        _jsonl_append(output / "token_preflight.jsonl", {"arm": arm, "pad": pad, **call})
        tokens = call.get("input_tokens")
        if type(tokens) is not int or tokens <= 0 or "failure" in call:
            raise RuntimeError(f"token preflight failed for {arm}; inspect artifact")
        return tokens

    unpadded = {arm: count(arm, 0) for arm in ARMS}
    target = max(unpadded.values())
    pads = {}
    fitted = {}
    for arm in ARMS:
        n, actual = 0, unpadded[arm]
        for _ in range(4):
            if actual == target:
                break
            n = max(0, n + target - actual)
            actual = count(arm, n)
        pads[arm], fitted[arm] = n, actual
    if max(fitted.values()) - min(fitted.values()) > TOKEN_SPREAD:
        raise RuntimeError("token preflight outside the frozen per-block tolerance")
    return {"padding_repeats": pads, "preflight_input_tokens": fitted, "unpadded": unpadded}


def token_spread(calls: dict) -> int | None:
    values = [calls[arm].get("input_tokens") for arm in ARMS]
    if any(type(n) is not int or n <= 0 for n in values):
        return None
    return max(values) - min(values)


def analyze(blocks: list[dict], surface: dict, sizes: tuple[int, int], seed: int) -> dict:
    groups: dict[tuple[int, str], dict[int, float]] = {}
    for row in surface["rows"]:
        key = (row["n"], row["config"])
        group = groups.setdefault(key, {})
        elapsed = float(row["time_us"])
        if row["correctness"] != "pass" or not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("invalid holdout measurement")
        if row["pair_id"] in group:
            raise ValueError("duplicate holdout pair")
        group[row["pair_id"]] = elapsed

    parent = _config_name(PARENT)
    total_pairs = surface["pairs"]
    if any(set(group) != set(range(total_pairs)) for group in groups.values()):
        raise ValueError("incomplete holdout pairs")
    oracle = {n: min(stats.median(groups[n, _config_name(c)].values()) for c in CONFIGS)
              for n in sizes}

    def gains(before: str, after: str, n: int) -> list[float]:
        return [math.log(groups[n, before][i] / groups[n, after][i]) for i in range(total_pairs)]

    @lru_cache(maxsize=None)
    def performance(before: str, after: str) -> dict:
        per_n = [gains(before, after, n) for n in sizes]
        pooled = [stats.mean(pair) for pair in zip(*per_n, strict=True)]
        return {
            "speedup_geomean": math.exp(stats.mean(pooled)),
            "lower95_paired_geomean": math.exp(_bootstrap_mean_ci(pooled, seed=seed, draws=4000)[0]),
            "by_size": [
                {"n": n, "speedup_geomean": math.exp(stats.mean(per_n[i])),
                 "lower95_paired": math.exp(_bootstrap_mean_ci(
                     per_n[i], seed=seed ^ n, draws=4000,
                 )[0])}
                for i, n in enumerate(sizes)
            ],
        }

    records: dict[str, list[dict]] = {arm: [] for arm in (*ARMS, "retain_parent")}
    for block in blocks:
        pre = block["precommit"]["scored"]["mapping"]
        for arm, outcomes in records.items():
            scored = block["arms"][arm]["scored"] if arm in ARMS else {
                "mapping": parent, "readback": None,
            }
            after = scored["mapping"]
            parent_perf = performance(parent, after) if after else None
            revision_perf = performance(pre, after) if pre and after else None
            outcomes.append({
                "block": block["block"], "precommit": pre, **scored,
                "pfg": bool(
                    revision_perf and revision_perf["lower95_paired_geomean"] > GAIN
                    and all(s["speedup_geomean"] >= 1 / GAIN for s in parent_perf["by_size"])
                ),
                "beats_parent": bool(
                    parent_perf and all(s["lower95_paired"] > GAIN for s in parent_perf["by_size"])
                ),
                "vs_precommit": revision_perf, "vs_parent": parent_perf,
                "oracle_regret": (stats.mean(
                    stats.median(groups[n, after].values()) / oracle[n] - 1 for n in sizes
                ) if after else None),
            })

    spreads = [token_spread(block["arms"]) for block in blocks]
    matched = all(x is not None and x <= TOKEN_SPREAD for x in spreads)
    return {
        "token_match_passed": matched, "per_block_token_spread": spreads,
        "arms": {
            arm: {
                "scheduled": len(rows), "valid": sum(r["mapping"] is not None for r in rows),
                "readback_both": (sum(all(r["readback"].values()) for r in rows)
                                  if arm in ARMS else None),
                "pfg": sum(r["pfg"] for r in rows),
                "beats_parent": sum(r["beats_parent"] for r in rows),
                "mean_oracle_regret_valid": (
                    stats.mean(r["oracle_regret"] for r in rows if r["oracle_regret"] is not None)
                    if any(r["oracle_regret"] is not None for r in rows) else None
                ),
                "decisions": rows,
            } for arm, rows in records.items()
        },
        "paired_pfg_contrasts": {
            f"{a}_minus_{b}": {
                "a_only": sum(x["pfg"] and not y["pfg"] for x, y in paired),
                "b_only": sum(y["pfg"] and not x["pfg"] for x, y in paired),
                "risk_difference": stats.mean(int(x["pfg"]) - int(y["pfg"]) for x, y in paired),
            }
            for a, b in itertools.combinations(records, 2)
            for paired in [list(zip(records[a], records[b], strict=True))]
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--blocks", type=int, default=12)
    parser.add_argument("--pairs", type=int, default=20)
    args = parser.parse_args()
    if args.blocks < 1 or args.pairs < 2:
        parser.error("require at least one block and two timing pairs")
    source, output = args.source.resolve(), args.output.resolve()
    binary = source / "mapping_factorial"
    binary_hash = sha256_file(binary)
    if json.loads((source / "experiment.json").read_text())["binary_sha256"] != binary_hash:
        raise ValueError("binary digest mismatch")
    digest = _ollama_model_digest(args.model)
    samples, profiles = load_evidence(source)
    cards, truth = feedback_cards(samples, profiles)
    output.mkdir(parents=True, exist_ok=False)
    # Exclude every previously evaluated size known to this experiment family.
    used = {SEARCH_SIZE, 1_048_579, 524_287, 728_461, 1_456_849, 1_302_097, 1_070_221}
    protocol = {
        "schema": "routeinfra.cuda-feedback-decision.v1", "model": args.model,
        "model_digest": digest, "seed": args.seed, "blocks": args.blocks, "pairs": args.pairs,
        "source": str(source), "binary_sha256": binary_hash,
        "evidence_sha256": {p.name: sha256_file(p) for p in [
            source / "timings.csv", *(source / f"ncu-{_config_name(c)}.csv" for c in SUPPORTED),
        ]},
        "runner_sha256": sha256_file(Path(__file__)),
        "surface_runner_sha256": sha256_file(Path(__file__).with_name("run_cuda_feedback_presentation.py")),
        "model_arms": ARMS, "zero_call_baseline": "retain_parent",
        "input_token_spread_max_per_block": TOKEN_SPREAD, "output_token_cap": CAP,
        "excluded_sizes": sorted(used),
        "pfg": "paired lower 95% speedup >1.02 over precommit; point speedup >=1/1.02 vs parent at each size",
        "beats_parent": "paired lower 95% speedup >1.02 vs parent at each size",
        "missing_or_invalid_decision": "zero wins; keep in scheduled denominator",
        "holdouts": "draw after frozen calls; no model access; one GPU surface shared by all blocks",
    }
    _write_json(output / "protocol.json", protocol)
    padding = fit_padding(args.model, cards, output, args.seed)
    _write_json(output / "padding.json", padding)
    print("Paired deployment choice: same retry allowance, timing/NCU/diagnosis, and parent control.",
          flush=True)
    blocks = []
    for i in range(args.blocks):
        seed = args.seed + 1009 * i
        rng = random.Random(seed)
        base = context(rng.sample(CONFIGS, k=len(CONFIGS)))
        pre = query(args.model, {**base, "feedback": cards[ARMS[0]]}, seed)
        unknown = dict.fromkeys(KEYS, "unknown")
        pre["scored"] = read_call(pre, base["menu"], unknown)
        _jsonl_append(output / "calls.jsonl", {"block": i, "arm": "precommit", **pre})
        previous = pre["response"]["choice"] if pre["scored"]["mapping"] else "none"
        calls = {}
        for arm in rng.sample(ARMS, k=len(ARMS)):
            prompt = post_prompt(base, previous, cards[arm], padding["padding_repeats"][arm])
            call = query(args.model, prompt, seed)
            call["scored"] = read_call(call, base["menu"], unknown if arm == ARMS[0] else truth)
            calls[arm] = call
            _jsonl_append(output / "calls.jsonl", {"block": i, "arm": arm, **call})
        blocks.append({"block": i, "precommit": pre, "arms": calls})
        print(f"{i + 1}/{args.blocks}: pre={previous}, token spread={token_spread(calls)}, "
              f"choices={ {a: c['scored']['mapping'] for a, c in calls.items()} }", flush=True)
    _write_json(output / "frozen_calls.json", blocks)
    if _ollama_model_digest(args.model) != digest or sha256_file(binary) != binary_hash:
        raise RuntimeError("model or binary identity changed during calls")
    sizes = _choose_hidden_sizes(args.seed, used)
    print(f"Model calls frozen; benchmarking two hidden sizes: {sizes}", flush=True)
    evaluation = _evaluate_surface(binary, sizes, pairs=args.pairs, seed=args.seed ^ 0xE7A1)
    _write_json(output / "holdout_evaluation.json", evaluation)
    analysis = analyze(blocks, evaluation, sizes, args.seed ^ 0xC1)
    _write_json(output / "results.json", {"holdout_sizes": sizes, **analysis})
    print({arm: {k: v for k, v in row.items() if k != "decisions"}
           for arm, row in analysis["arms"].items()}, flush=True)


if __name__ == "__main__":
    main()
