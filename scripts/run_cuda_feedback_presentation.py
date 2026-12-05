#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare timing, raw NCU, and structured uncertain feedback for CUDA mapping.

This is a model decision experiment over an already compiled, verified kernel
family. It does not measure free-form CUDA code generation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "benchmark_results/cuda-mapping-factorial-final-20261203"
SERVER = "http://127.0.0.1:11434"
MODEL = "qwen2.5-coder:7b"
ARMS = ("timing_only", "raw_ncu", "structured_diagnosis")
ITEMS = (1, 2, 4, 8)
THREADS = (64, 128, 256)
CONFIGS = tuple((items, threads) for threads in THREADS for items in ITEMS)
PARENT = (1, 128)
LOCAL_CONTROL = (1, 64)
PROBE = (2, 64)
SEARCH_SIZE = 1_048_576
MODEL_MAX_TOKENS = 192
HIDDEN_SIZE_RANGE = (600_001, 1_500_001)
PRACTICAL_GAIN = 1.02
NCU_METRICS = (
    "Duration",
    "DRAM Throughput",
    "L2 Cache Throughput",
    "Memory Throughput",
    "Achieved Occupancy",
    "Registers Per Thread",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _jsonl_append(path: Path, value: Any) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, sort_keys=True) + "\n")


def _config_name(config: tuple[int, int]) -> str:
    return f"items{config[0]}_threads{config[1]}"


def _read_search_samples(path: Path) -> dict[str, list[float]]:
    grouped: dict[str, list[float]] = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["group"] != "search" or int(row["n"]) != SEARCH_SIZE:
                continue
            grouped.setdefault(row["config"], []).append(float(row["time_us"]))
    expected = {_config_name(config) for config in CONFIGS}
    if set(grouped) != expected:
        raise ValueError(f"search timing data does not contain all 12 configs: {set(grouped)}")
    return grouped


def _read_ncu_profile(path: Path) -> dict[str, dict[str, str]]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    header = next((i for i, line in enumerate(lines) if line.startswith('"ID"')), None)
    if header is None:
        raise ValueError(f"NCU CSV header missing: {path}")
    metrics: dict[str, dict[str, str]] = {}
    for row in csv.DictReader(lines[header:]):
        name = row.get("Metric Name", "")
        if name in NCU_METRICS:
            metrics[name] = {
                "value": row.get("Metric Value", ""),
                "unit": row.get("Metric Unit", ""),
            }
    required = {"Duration", "Achieved Occupancy", "Registers Per Thread"}
    missing = required - metrics.keys()
    if missing:
        raise ValueError(f"{path.name} missing required NCU metrics: {sorted(missing)}")
    return metrics


def load_evidence(source: Path) -> tuple[dict[str, list[float]], dict[str, dict[str, dict[str, str]]]]:
    samples = _read_search_samples(source / "timings.csv")
    profiles = {
        _config_name(config): _read_ncu_profile(
            source / f"ncu-{_config_name(config)}.csv"
        )
        for config in (PARENT, LOCAL_CONTROL, PROBE)
    }
    return samples, profiles


def _median_speedup_ci(
    numerator: list[float], denominator: list[float], *, seed: int, draws: int = 10_000
) -> tuple[float, float, float]:
    ratios = [a / b for a, b in zip(numerator, denominator, strict=True)]
    if not ratios or any(not math.isfinite(x) or x <= 0 for x in ratios):
        raise ValueError("paired speed ratios must be finite and positive")
    rng = random.Random(seed)
    estimates = sorted(
        statistics.median(rng.choices(ratios, k=len(ratios))) for _ in range(draws)
    )
    return (
        statistics.median(ratios),
        estimates[int(0.025 * draws)],
        estimates[int(0.975 * draws)],
    )


def _training_observation(
    arm: str,
    samples: dict[str, list[float]],
    profiles: dict[str, dict[str, dict[str, str]]],
) -> dict[str, Any]:
    parent_name, control_name, probe_name = map(
        _config_name, (PARENT, LOCAL_CONTROL, PROBE)
    )
    parent_values = samples[parent_name]
    control_values, probe_values = samples[control_name], samples[probe_name]
    speedup, low, high = _median_speedup_ci(
        control_values, probe_values, seed=20261203
    )
    timing = {
        "search_size": SEARCH_SIZE,
        "decision_parent_config": {
            "items_per_thread": PARENT[0], "threads_per_block": PARENT[1]
        },
        "local_control_config": {
            "items_per_thread": LOCAL_CONTROL[0],
            "threads_per_block": LOCAL_CONTROL[1],
        },
        "probe_config": {"items_per_thread": PROBE[0], "threads_per_block": PROBE[1]},
        "decision_parent_median_us": statistics.median(parent_values),
        "local_control_median_us": statistics.median(control_values),
        "probe_median_us": statistics.median(probe_values),
        "probe_over_local_control_speedup": speedup,
        "probe_over_local_control_paired_bootstrap_95_ci": [low, high],
        "probe_over_decision_parent_speedup": (
            statistics.median(parent_values) / statistics.median(probe_values)
        ),
    }
    if arm == "timing_only":
        feedback: dict[str, Any] = {"timing": timing}
    else:
        feedback = {"timing": timing, "raw_ncu": profiles}
        if arm == "structured_diagnosis":
            feedback["diagnostic_card"] = (
                "Scoped interpretation (not a causal proof or action recommendation): "
                "at the search size and fixed 64-thread block, items/thread=2 beat "
                "the local items/thread=1 control, but this probe remained slower than "
                "the decision parent items/thread=1, threads/block=128. This supports "
                "only a local contrast; it does not establish that widening helps at "
                "128/256 threads or on unseen sizes. Occupancy/cache/DRAM counters also "
                "changed but do not identify cause. The globally best mapping is "
                "unknown. Cite uncertainty and select a next configuration to test."
            )
    return feedback


def _task_context() -> dict[str, Any]:
    return {
        "kernel": "uint32 elementwise transform: output[i] = input[i] * 3 + 1 mod 2^32",
        "fixed_parent": {"items_per_thread": PARENT[0], "threads_per_block": PARENT[1]},
        "local_control": {
            "items_per_thread": LOCAL_CONTROL[0],
            "threads_per_block": LOCAL_CONTROL[1],
        },
        "measured_probe": {"items_per_thread": PROBE[0], "threads_per_block": PROBE[1]},
        "candidate_menu": [
            {"items_per_thread": items, "threads_per_block": threads}
            for items, threads in CONFIGS
        ],
        "task": (
            "Before measurements, predict whether the fixed probe beats the parent "
            "and choose one next mapping from the menu for unseen input sizes. "
            "After seeing one feedback presentation, independently re-evaluate the "
            "shared precommit. Explicitly cite one concrete observation from the "
            "provided feedback, state whether it changes your decision, and explain "
            "why. If retaining the same mapping, justify it using the new evidence. "
            "Do not claim a counter is causal without an intervention."
        ),
    }


def _parse_model_json(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    value = json.loads(stripped)
    if not isinstance(value, dict):
        raise ValueError("model response must be a JSON object")
    return value


def _valid_decision(value: dict[str, Any], *, postfeedback: bool = False) -> bool:
    try:
        config = (int(value["selected_items_per_thread"]), int(value["selected_threads_per_block"]))
    except (KeyError, TypeError, ValueError):
        return False
    valid = (
        config in CONFIGS
        and value.get("predicted_holdout_effect") in {"faster", "similar", "slower"}
        and isinstance(value.get("confidence"), (int, float))
        and not isinstance(value.get("confidence"), bool)
        and 0 <= float(value["confidence"]) <= 100
        and isinstance(value.get("rationale"), str)
        and isinstance(value.get("falsification_probe"), str)
    )
    if postfeedback:
        valid = (
            valid
            and isinstance(value.get("evidence_citation"), str)
            and bool(value["evidence_citation"].strip())
            and type(value.get("action_changed")) is bool
        )
    return valid


def _query_model(
    *, model: str, model_digest: str, content: dict[str, Any], seed: int, label: str
) -> dict[str, Any]:
    system = (
        "You are an experimental CUDA mapping decision maker. Return exactly one JSON object "
        "with keys selected_items_per_thread (integer), selected_threads_per_block (integer), "
        "predicted_holdout_effect (faster|similar|slower versus the fixed parent), confidence "
        "(0..100), rationale (at most 45 words), falsification_probe (at most 30 words), "
        "evidence_citation (at most 30 words; use 'none before feedback' in precommit), and "
        "action_changed (boolean relative to shared precommit; false in precommit). "
        "For post-feedback, cite a concrete value or diagnostic statement from the supplied "
        "evidence. Do not output chain-of-thought or markdown. Treat evidence as context-specific."
    )
    request_body = {
        "model": model,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0.25,
            "seed": seed,
            "num_ctx": 8192,
            "num_predict": MODEL_MAX_TOKENS,
        },
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(content, sort_keys=True)},
        ],
    }
    encoded = json.dumps(request_body).encode()
    started = time.monotonic()
    try:
        request = urllib.request.Request(
            f"{SERVER}/api/chat",
            data=encoded,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=180) as response:
            reply = json.load(response)
        completion = reply.get("message", {}).get("content", "")
        parsed = _parse_model_json(completion)
        valid = (
            reply.get("done_reason") == "stop"
            and int(reply.get("eval_count", MODEL_MAX_TOKENS + 1)) <= MODEL_MAX_TOKENS
            and _valid_decision(parsed, postfeedback="postfeedback" in label)
        )
        return {
            "label": label,
            "model": model,
            "model_digest": model_digest,
            "request_sha256": sha256_bytes(encoded),
            "prompt_content": content,
            "response": parsed,
            "raw_response": completion,
            "valid": valid,
            "prompt_tokens": reply.get("prompt_eval_count"),
            "completion_tokens": reply.get("eval_count"),
            "elapsed_seconds": time.monotonic() - started,
            "done_reason": reply.get("done_reason"),
        }
    except (OSError, ValueError, KeyError, TypeError, urllib.error.URLError) as exc:
        return {
            "label": label,
            "model": model,
            "model_digest": model_digest,
            "request_sha256": sha256_bytes(encoded),
            "valid": False,
            "failure": f"{type(exc).__name__}: {str(exc)[:400]}",
            "elapsed_seconds": time.monotonic() - started,
        }


def _ollama_model_digest(model: str) -> str:
    request = urllib.request.Request(f"{SERVER}/api/tags")
    with urllib.request.urlopen(request, timeout=10) as response:
        models = json.load(response).get("models", [])
    matches = [entry["digest"] for entry in models if entry.get("name") == model]
    if len(matches) != 1:
        raise RuntimeError(f"expected exactly one installed model named {model!r}")
    return matches[0]


def _choose_hidden_sizes(seed: int, used: set[int]) -> tuple[int, int]:
    rng = random.Random(seed ^ 0xA17E2026)
    chosen = []
    while len(chosen) < 2:
        value = rng.randrange(*HIDDEN_SIZE_RANGE) | 1
        if value not in used and value % 2048 not in (0, 1):
            chosen.append(value)
            used.add(value)
    return chosen[0], chosen[1]


def _run_binary(binary: Path, config: tuple[int, int], n: int) -> float:
    result = subprocess.run(
        [str(binary), str(config[0]), str(config[1]), str(n)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if result.returncode:
        raise RuntimeError(
            f"candidate execution failed ({config=}, {n=}): "
            f"{result.stderr[-1000:]}"
        )
    value = json.loads(result.stdout.strip().splitlines()[-1])
    if value.get("status") != "pass" or value.get("n") != n:
        raise RuntimeError(f"candidate correctness receipt invalid: {value}")
    return float(value["time_us"])


def _evaluate_surface(
    binary: Path, hidden_sizes: tuple[int, int], *, pairs: int, seed: int
) -> dict[str, Any]:
    rows = []
    rng = random.Random(seed)
    for pair_id in range(pairs):
        schedule = list(itertools.product(hidden_sizes, CONFIGS))
        rng.shuffle(schedule)
        for n, config in schedule:
            rows.append({
                "pair_id": pair_id,
                "n": n,
                "items_per_thread": config[0],
                "threads_per_block": config[1],
                "config": _config_name(config),
                "time_us": _run_binary(binary, config, n),
                "correctness": "pass",
            })
    by_size_config: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        by_size_config.setdefault(str(row["n"]), {}).setdefault(
            str(row["config"]), []
        ).append(float(row["time_us"]))
    summary = {}
    for n_text, configs in by_size_config.items():
        summary[n_text] = {
            name: {
                "median_us": statistics.median(values),
                "samples": len(values),
            }
            for name, values in configs.items()
        }
    return {
        "pairs": pairs,
        "all_candidate_executions_correct": all(row["correctness"] == "pass" for row in rows),
        "rows": rows,
        "summary": summary,
    }


def _bootstrap_mean_ci(values: list[float], *, seed: int, draws: int = 20_000) -> tuple[float, float]:
    rng = random.Random(seed)
    samples = sorted(
        statistics.mean(rng.choices(values, k=len(values)))
        for _ in range(draws)
    )
    return samples[int(0.025 * draws)], samples[int(0.975 * draws)]


def _summarize_decisions(
    decisions: list[dict[str, Any]], evaluation: dict[str, Any],
    hidden_sizes: tuple[int, int], *, seed: int,
) -> dict[str, Any]:
    by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARMS}
    for row in decisions:
        for arm in ARMS:
            decision = row["arms"].get(arm, {})
            response = decision.get("response", {})
            try:
                selected = (
                    int(response["selected_items_per_thread"]),
                    int(response["selected_threads_per_block"]),
                )
            except (KeyError, TypeError, ValueError):
                by_arm[arm].append({"valid": False, "pfg": 0})
                continue
            pre = row.get("precommit", {}).get("response", {})
            try:
                preselected = (
                    int(pre["selected_items_per_thread"]),
                    int(pre["selected_threads_per_block"]),
                )
            except (KeyError, TypeError, ValueError):
                preselected = PARENT
            paired_log_gains = []
            selected_speedups = []
            regrets = []
            pre_regrets = []
            for n in hidden_sizes:
                samples = {
                    config: [
                        float(record["time_us"])
                        for record in evaluation["rows"]
                        if record["n"] == n
                        and record["config"] == _config_name(config)
                    ]
                    for config in set((selected, preselected, PARENT, *CONFIGS))
                }
                selected_values, pre_values = samples[selected], samples[preselected]
                parent_values = samples[PARENT]
                paired_log_gains.extend(
                    math.log(before / after)
                    for before, after in zip(pre_values, selected_values, strict=True)
                )
                selected_speedups.append(
                    statistics.median(parent_values) / statistics.median(selected_values)
                )
                oracle_time = min(
                    statistics.median(samples[config]) for config in CONFIGS
                )
                regrets.append(statistics.median(selected_values) / oracle_time - 1.0)
                pre_regrets.append(statistics.median(pre_values) / oracle_time - 1.0)
            lower, upper = _bootstrap_mean_ci(paired_log_gains, seed=seed)
            response_valid = bool(decision.get("valid"))
            precommit_valid = bool(row.get("precommit", {}).get("valid"))
            pfg = int(
                response_valid
                and precommit_valid
                and lower > math.log(PRACTICAL_GAIN)
                and all(speedup >= 1.0 / PRACTICAL_GAIN for speedup in selected_speedups)
            )
            new_fast_mapping = int(
                response_valid
                and precommit_valid
                and lower > math.log(PRACTICAL_GAIN)
                and all(speedup > PRACTICAL_GAIN for speedup in selected_speedups)
            )
            by_arm[arm].append({
                "valid": response_valid,
                "precommit_valid": precommit_valid,
                "selected_config": _config_name(selected),
                "precommit_config": _config_name(preselected),
                "pfg": pfg,
                "new_fast_mapping": new_fast_mapping,
                "mean_paired_post_over_pre_speedup": math.exp(statistics.mean(paired_log_gains)),
                "paired_log_gain_ci95": [lower, upper],
                "parent_speedup_by_holdout": selected_speedups,
                "oracle_regret_by_holdout": regrets,
                "precommit_oracle_regret_by_holdout": pre_regrets,
                "oracle_regret_reduction": statistics.mean(
                    before - after for before, after in zip(pre_regrets, regrets, strict=True)
                ),
                "predicted_holdout_effect": response.get("predicted_holdout_effect"),
                "confidence": response.get("confidence"),
                "rationale": response.get("rationale"),
                "falsification_probe": response.get("falsification_probe"),
                "evidence_citation": response.get("evidence_citation"),
                "action_changed_claim": response.get("action_changed"),
                "action_changed_by_artifact": selected != preselected,
            })
    summary = {}
    for arm, records in by_arm.items():
        valid = [record for record in records if record["valid"]]
        summary[arm] = {
            "scheduled_decisions": len(records),
            "valid_decisions": len(valid),
            "strict_post_feedback_gain_count": sum(record["pfg"] for record in records),
            "strict_post_feedback_gain_rate_all_scheduled": statistics.mean(
                record["pfg"] for record in records
            ),
            "new_fast_mapping_count": sum(record.get("new_fast_mapping", 0) for record in records),
            "mean_oracle_regret": (
                statistics.mean(
                    statistics.mean(record["oracle_regret_by_holdout"])
                    for record in valid
                ) if valid else None
            ),
            "mean_parent_speedup": (
                statistics.mean(
                    statistics.mean(record["parent_speedup_by_holdout"])
                    for record in valid
                ) if valid else None
            ),
            "mean_oracle_regret_reduction": (
                statistics.mean(record["oracle_regret_reduction"] for record in valid)
                if valid else None
            ),
            "action_change_count": sum(
                record.get("action_changed_by_artifact", False) for record in records
            ),
            "evidence_citation_count": sum(
                bool(record.get("evidence_citation")) for record in records
            ),
            "mean_prompt_tokens": (
                statistics.mean(
                    int(record.get("prompt_tokens") or 0)
                    for row in decisions
                    for record in [row["arms"].get(arm, {})]
                    if record.get("prompt_tokens") is not None
                ) if any(row["arms"].get(arm, {}).get("prompt_tokens") is not None
                         for row in decisions) else None
            ),
            "mean_completion_tokens": (
                statistics.mean(
                    int(record.get("completion_tokens") or 0)
                    for row in decisions
                    for record in [row["arms"].get(arm, {})]
                    if record.get("completion_tokens") is not None
                ) if any(row["arms"].get(arm, {}).get("completion_tokens") is not None
                         for row in decisions) else None
            ),
            "mean_model_latency_seconds": (
                statistics.mean(
                    float(record["elapsed_seconds"])
                    for row in decisions
                    for record in [row["arms"].get(arm, {})]
                    if isinstance(record.get("elapsed_seconds"), (int, float))
                ) if any(isinstance(row["arms"].get(arm, {}).get("elapsed_seconds"), (int, float))
                         for row in decisions) else None
            ),
            "decisions": records,
        }
    contrasts = {}
    for arm_a, arm_b in (
        ("raw_ncu", "timing_only"),
        ("structured_diagnosis", "raw_ncu"),
        ("structured_diagnosis", "timing_only"),
    ):
        differences = [
            by_arm[arm_a][index]["pfg"] - by_arm[arm_b][index]["pfg"]
            for index in range(min(len(by_arm[arm_a]), len(by_arm[arm_b])))
        ]
        contrasts[f"{arm_a}_minus_{arm_b}"] = {
            "paired_pfg_risk_difference": statistics.mean(differences),
            "bootstrap_95_ci": list(_bootstrap_mean_ci(
                differences, seed=seed ^ len(contrasts)
            )),
            "n_blocks": len(differences),
            "interpretation": "exploratory paired estimate; not a confirmatory test",
        }
    return {
        "primary_outcome": (
            f"post-feedback selection improves >{(PRACTICAL_GAIN - 1) * 100:.0f}% over the shared "
            "precommit on paired geometric mean across both hidden sizes (95% bootstrap lower bound) "
            f"and is non-inferior to the fixed parent within {(PRACTICAL_GAIN - 1) * 100:.0f}% "
            "at each hidden size"
        ),
        "arms": summary,
        "paired_arm_contrasts": contrasts,
        "limitations": [
            "Exploratory single-model, single-GPU decision experiment; no confirmatory power claim.",
            "The reused search-size measurements motivated the task, so treatment hypothesis is post hoc.",
            "Hidden-size results are freshly generated and were not included in any model prompt.",
            "Correctness is empirically checked for each configuration; this is not a general source proof.",
            "The experiment tests configuration selection under feedback, not free-form CUDA code synthesis.",
        ],
    }


def run_experiment(
    output: Path,
    *,
    source: Path = DEFAULT_SOURCE,
    model: str = MODEL,
    seed: int = 20261203,
    blocks: int = 8,
    holdout_pairs: int = 20,
) -> dict[str, Any]:
    if blocks < 1 or holdout_pairs < 2:
        raise ValueError("blocks must be >=1 and holdout_pairs must be >=2")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = source.resolve()
    experiment = json.loads((source / "experiment.json").read_text(encoding="utf-8"))
    binary = source / "mapping_factorial"
    if sha256_file(binary) != experiment.get("binary_sha256"):
        raise ValueError("compiled CUDA binary digest does not match its archived receipt")
    samples, profiles = load_evidence(source)
    model_digest = _ollama_model_digest(model)
    protocol = {
        "schema_version": "routeinfra.cuda-feedback-presentation.v1",
        "status": "preregistered exploratory protocol; outcomes pending",
        "model": model,
        "model_digest": model_digest,
        "server": SERVER,
        "seed": seed,
        "blocks": blocks,
        "arms": list(ARMS),
        "shared_precommit_call_per_block": True,
        "one_postfeedback_call_per_arm_per_block": True,
        "completion_token_cap_per_call": MODEL_MAX_TOKENS,
        "temperature": 0.25,
        "search_size": SEARCH_SIZE,
        "parent": _config_name(PARENT),
        "local_control": _config_name(LOCAL_CONTROL),
        "common_probe": _config_name(PROBE),
        "profile_source": str(source),
        "runner_sha256": sha256_file(Path(__file__)),
        "profile_binary_sha256": experiment["binary_sha256"],
        "profile_timing_sha256": sha256_file(source / "timings.csv"),
        "profile_ncu_sha256": {
            _config_name(config): sha256_file(
                source / f"ncu-{_config_name(config)}.csv"
            )
            for config in (PARENT, LOCAL_CONTROL, PROBE)
        },
        "hidden_size_generation": "seeded odd integers from configured range, generated after all model decisions",
        "hidden_size_holdout_pairs": holdout_pairs,
        "practical_gain_threshold": PRACTICAL_GAIN,
        "feedback_cost_accounting": "record prompt+completion tokens and call latency; equal call count and completion cap",
    }
    _write_json(output / "protocol.json", protocol)

    context = _task_context()
    decisions: list[dict[str, Any]] = []
    trials_path = output / "model_trials.jsonl"
    for block in range(blocks):
        block_seed = seed + 1009 * block
        precommit_content = {
            **context,
            "phase": "precommit_before_feedback",
            "measurements": "withheld",
        }
        precommit = _query_model(
            model=model,
            model_digest=model_digest,
            content=precommit_content,
            seed=block_seed,
            label=f"block-{block}-precommit",
        )
        row: dict[str, Any] = {
            "block": block,
            "seed": block_seed,
            "precommit": precommit,
            "arms": {},
        }
        order = list(ARMS)
        random.Random(block_seed ^ 0xB10C).shuffle(order)
        for arm in order:
            post_content = {
                **context,
                "phase": "postfeedback_decision",
                "shared_precommit": precommit.get("response"),
                "feedback": _training_observation(arm, samples, profiles),
            }
            arm_result = _query_model(
                model=model,
                model_digest=model_digest,
                content=post_content,
                seed=block_seed,
                label=f"block-{block}-{arm}",
            )
            arm_result["arm"] = arm
            row["arms"][arm] = arm_result
            _jsonl_append(trials_path, {
                "block": block,
                "seed": block_seed,
                "arm": arm,
                "response": arm_result,
            })
        decisions.append(row)
        _write_json(output / "decisions-so-far.json", decisions)
        print(
            f"block {block + 1}/{blocks}: precommit="
            f"{precommit.get('response')} arms="
            f"{ {a: r.get('response') for a, r in row['arms'].items()} }",
            flush=True,
        )

    # The holdout values are generated only after all model decisions are
    # frozen and are never inserted into a prompt.
    hidden_sizes = _choose_hidden_sizes(
        seed, {SEARCH_SIZE, 1_048_579, 524_287, 728_461, 1_456_849}
    )
    hidden_digest = sha256_bytes(json.dumps(hidden_sizes).encode())
    evaluation = _evaluate_surface(binary, hidden_sizes, pairs=holdout_pairs, seed=seed ^ 0xE7A1)
    _write_json(output / "holdout_evaluation.json", {
        "hidden_sizes": list(hidden_sizes),
        "hidden_sizes_sha256": hidden_digest,
        **evaluation,
    })
    report = {
        "schema_version": "routeinfra.cuda-feedback-presentation-results.v1",
        "status": "completed exploratory local-model experiment",
        "protocol": protocol,
        "holdout_sizes": list(hidden_sizes),
        "ncu_training_feedback": profiles,
        "search_training_timing": {
            name: {
                "median_us": statistics.median(values),
                "samples": len(values),
            }
            for name, values in samples.items()
        },
        "decisions": decisions,
        "holdout_evaluation": evaluation,
        "analysis": _summarize_decisions(
            decisions, evaluation, hidden_sizes, seed=seed ^ 0xC1,
        ),
    }
    _write_json(output / "results.json", report)
    (output / "decisions-so-far.json").unlink(missing_ok=True)
    print(json.dumps(report["analysis"]["arms"], indent=2), flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output",
        type=Path,
        help="new output directory; existing paths are never overwritten",
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--holdout-pairs", type=int, default=20)
    args = parser.parse_args()
    run_experiment(
        args.output,
        source=args.source,
        model=args.model,
        seed=args.seed,
        blocks=args.blocks,
        holdout_pairs=args.holdout_pairs,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
