#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Paired, local calibration of CUDA timing-evidence comprehension."""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
import urllib.request
from pathlib import Path
from typing import Any

from run_cuda_feedback_presentation import (
    DEFAULT_SOURCE,
    MODEL,
    SERVER,
    _config_name,
    _jsonl_append,
    _ollama_model_digest,
    _parse_model_json,
    _read_search_samples,
    _write_json,
    sha256_bytes,
    sha256_file,
)

ARMS = ("legacy_ratio", "explicit_latency_ratio")
FOLLOWUP_ARMS = ("explicit_latency_ratio", "computed_relations")
COMPARISONS = ("probe_vs_parent", "probe_vs_local")
SYSTEM = (
    "Read the provided CUDA timing evidence. Reply with a JSON object containing "
    'exactly "probe_vs_parent" and "probe_vs_local", each either "faster" or '
    '"slower". Compare the probe latency with each named reference separately. '
    "Do not recommend a configuration or infer effects at other input sizes."
)
CAP = 64


def fixtures(
    parent: float, local: float, probe: float, *, synthetic_seed: int | None = None,
) -> list[dict[str, Any]]:
    # Every numeric fixture and its reversal share the same probe latency.
    # Balanced direction prevents success by memorizing the motivating example.
    pairs = [
        (parent, local, probe),
        (12.4, 6.1, 8.3),
        (9.3, 11.7, 7.6),
        (8.5, 5.3, 12.1),
        (15.3, 19.7, 15.8),
        (9.2, 7.4, 8.8),
    ]
    if synthetic_seed is not None:
        rng = random.Random(synthetic_seed)
        directions = [(-1, 1), (1, -1), (1, 1), (-1, -1), (-1, 1)]
        pairs = [(parent, local, probe)]
        for p_sign, c_sign in directions:
            x = rng.randint(600, 1900) / 100
            p = x + p_sign * rng.randint(25, 340) / 100
            c = x + c_sign * rng.randint(25, 340) / 100
            pairs.append((p, c, x))
    rows = []
    for i, (p, c, x) in enumerate(pairs):
        for reverse in (False, True):
            a, b = (2 * x - p, 2 * x - c) if reverse else (p, c)
            if min(a, b, x) <= 0 or x in (a, b):
                raise ValueError("fixtures must contain positive, distinct comparison timings")
            rows.append({
                "case": f"{i}-{'reverse' if reverse else 'base'}",
                "pair": i,
                "provenance": "measured_medians" if i == 0 and not reverse else "synthetic",
                "latency_us": {"parent": a, "local": b, "probe": x},
                "expected": {
                    "probe_vs_parent": "faster" if x < a else "slower",
                    "probe_vs_local": "faster" if x < b else "slower",
                },
            })
    return rows


def evidence(case: dict[str, Any], arm: str) -> dict[str, Any]:
    t = case["latency_us"]
    if arm == "legacy_ratio":
        ratios = {
            "probe_over_decision_parent_speedup": round(t["parent"] / t["probe"], 4),
            "probe_over_local_control_speedup": round(t["local"] / t["probe"], 4),
            "legend": "Speedup is reference latency divided by probe latency.",
        }
    elif arm in FOLLOWUP_ARMS:
        ratios = {
            "probe_latency_divided_by_parent_latency": round(t["probe"] / t["parent"], 4),
            "probe_latency_divided_by_local_latency": round(t["probe"] / t["local"], 4),
            "legend": "Below 1 means the probe is faster; above 1 means the probe is slower.",
        }
        if arm == "computed_relations":
            ratios["measured_latency_comparisons"] = [
                {"reference": ref, "probe_is": "faster" if t["probe"] < t[ref] else "slower"}
                for ref in ("parent", "local")
            ]
    else:
        raise ValueError(f"unknown arm: {arm}")
    return {"median_latency_us": {k: round(v, 4) for k, v in t.items()}, **ratios}


def score(response: Any, expected: dict[str, str], *, complete: bool) -> dict[str, Any]:
    valid = (
        complete and isinstance(response, dict) and set(response) == set(COMPARISONS)
        and all(response[k] in ("faster", "slower") for k in COMPARISONS)
    )
    checks = {key: valid and response[key] == expected[key] for key in COMPARISONS}
    return {"valid": valid, **checks, "both_correct": all(checks.values())}


def query(model: str, card: dict[str, Any], seed: int) -> dict[str, Any]:
    request_body = {
        "model": model,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.25, "seed": seed, "num_predict": CAP, "num_ctx": 8192},
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": json.dumps(card, sort_keys=True)},
        ],
    }
    encoded = json.dumps(request_body).encode()
    result: dict[str, Any] = {"request_sha256": sha256_bytes(encoded), "request": request_body}
    start = time.monotonic()
    try:
        request = urllib.request.Request(
            f"{SERVER}/api/chat", data=encoded, headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            reply = json.load(response)
        result.update(
            raw_response=reply["message"]["content"],
            prompt_tokens=reply.get("prompt_eval_count"),
            completion_tokens=reply.get("eval_count"),
            done_reason=reply.get("done_reason"),
        )
        result["response"] = _parse_model_json(result["raw_response"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["wall_seconds"] = time.monotonic() - start
    return result


def summarize(
    rows: list[dict[str, Any]], arms: tuple[str, ...] = ARMS,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for arm in arms:
        trials = [r for r in rows if r["arm"] == arm]
        tokens = [r["call"]["prompt_tokens"] for r in trials if r["call"].get("prompt_tokens")]
        results = {key: sum(r["score"][key] for r in trials) for key in (
            "valid", *COMPARISONS, "both_correct",
        )}
        by_case = {r["fixture"]["case"]: r["score"]["both_correct"] for r in trials}
        reversal_pass = sum(
            by_case.get(f"{i}-base", False) and by_case.get(f"{i}-reverse", False)
            for i in range(6)
        )
        output[arm] = {
            "scheduled": len(trials), **results, "all_directions_correct_pairs": reversal_pass,
            "measured_case_correct": by_case.get("0-base", False),
            "mean_prompt_tokens": statistics.mean(tokens) if tokens else None,
        }
    target = output[arms[-1]]
    output["gated_arm"] = arms[-1]
    output["readback_gate_passed"] = (
        target["scheduled"] == 12 and target["both_correct"] >= 11
        and target["all_directions_correct_pairs"] >= 5 and target["measured_case_correct"]
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--computed-followup", action="store_true")
    args = parser.parse_args()
    timing_file = args.source / "timings.csv"
    samples = _read_search_samples(timing_file)
    medians = [statistics.median(samples[_config_name(c)]) for c in ((1, 128), (1, 64), (2, 64))]
    arms = FOLLOWUP_ARMS if args.computed_followup else ARMS
    synthetic_seed = args.seed ^ 0xC0A5 if args.computed_followup else None
    cases = fixtures(*medians, synthetic_seed=synthetic_seed)
    digest = _ollama_model_digest(args.model)
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "schema": "routeinfra.cuda-feedback-readback.v1", "model": args.model,
        "model_digest": digest, "seed": args.seed, "completion_cap": CAP,
        "runner_sha256": sha256_file(Path(__file__)),
        "baseline_runner_sha256": sha256_file(Path(__file__).with_name(
            "run_cuda_feedback_presentation.py",
        )),
        "timing_sha256": sha256_file(timing_file),
        "fixtures": cases, "arms": arms, "synthetic_seed": synthetic_seed,
        "gated_arm": arms[-1],
        "gate": ">=11/12 both correct, >=5/6 reversal pairs, and real case correct",
        "scope": "readback only; control input-token costs separately in downstream arm comparison",
    }
    _write_json(args.output / "protocol.json", protocol)
    rng = random.Random(args.seed)
    rng.shuffle(cases)
    rows = []
    print("Readback calibration: one archived timing case and 11 synthetic direction controls.",
          flush=True)
    for case in cases:
        order = rng.sample(arms, k=len(arms))
        seed = rng.randrange(2**31)
        for arm in order:
            call = query(args.model, evidence(case, arm), seed)
            tokens = call.get("completion_tokens")
            marks = score(
                call.get("response"), case["expected"],
                complete=call.get("done_reason") == "stop" and type(tokens) is int
                and 0 < tokens <= CAP,
            )
            row = {"fixture": case, "arm": arm, "seed": seed, "call": call, "score": marks}
            _jsonl_append(args.output / "calls.jsonl", row)
            rows.append(row)
        print(f'{case["case"]}: ' + ", ".join(
            f'{r["arm"]}={r["score"]["both_correct"]}' for r in rows[-2:]
        ), flush=True)
    if _ollama_model_digest(args.model) != digest:
        raise RuntimeError("model digest changed during calibration; calls retained for inspection")
    results = summarize(rows, arms)
    _write_json(args.output / "results.json", results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
