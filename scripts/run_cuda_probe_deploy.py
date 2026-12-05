#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""One-probe search and separate deployment replay on two CUDA workloads."""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import subprocess
import urllib.request
from functools import lru_cache
from pathlib import Path

from run_cuda_feedback_presentation import (
    CONFIGS, DEFAULT_SOURCE, MODEL, PARENT, ROOT, SERVER,
    _bootstrap_mean_ci, _jsonl_append, _ollama_model_digest, _parse_model_json, _run_binary,
    _write_json, sha256_file,
)

GAIN = 1.02
HEADROOM = 1.05
ARMS = ("llm_probe", "random_probe", "heuristic_probe")
TASKS = {
    "elementwise": {
        "description": "uint32 elementwise output[i] = 3*input[i]+1 modulo 2^32",
        "menu": {c: f"{c[0]} items/thread, {c[1]} threads/block" for c in CONFIGS},
        "parent": PARENT, "heuristic": (1, 256),
        "calibration": (812_441, 1_193_407), "search": 999_827, "holdout": (943_877, 1_411_951),
        "expected": "low_headroom",
    },
    "transpose": {
        "description": "out[x,y] = in[y,x] on a square row-major uint32 matrix",
        "menu": {
            (1, 32): "direct, contiguous input, strided output, 32x8 block",
            (2, 32): "32x32 shared tile, no padding, 32x8 block",
            (3, 16): "16x16 shared tile, one extra column, 16x8 block",
            (3, 32): "32x32 shared tile, one extra column, 32x8 block",
        },
        "parent": (1, 32), "heuristic": (3, 32),
        "calibration": (989, 1453), "search": 1249, "holdout": (1109, 1571),
        "expected": "headroom",
    },
}


def query(model: str, phase: str, content: dict, seed: int) -> dict:
    rule = {
        "probe": "Choose exactly one unmeasured menu ID to benchmark against the current parent. "
                 'Return only JSON {"probe":"ID"}. Do not choose the parent.',
        "deploy": "Select what to deploy for unseen dimensions. Prefer keeping a known-correct "
                  "parent unless the measured probe shows a material reliable improvement. "
                  'Return only JSON {"deploy":"parent"} or {"deploy":"probe"}.',
        "purchase": "Decide whether to buy one full confirmation benchmark for this unseen size. "
                    "Compare projected total kernel savings in seconds against confirmation cost. "
                    "The information-acquisition cost has already been incurred; do not charge it again "
                    "for this choice. Prior receipts are noisy and transfer across dimensions is uncertain. "
                    'Return only JSON {"purchase":"stop"} or {"purchase":"<candidate ID>"}.',
    }[phase]
    body = {
        "model": model, "format": "json", "stream": False,
        "options": {"seed": seed, "temperature": 0.25, "num_predict": 64, "num_ctx": 4096},
        "messages": [
            {"role": "system", "content": rule}, {"role": "user", "content": json.dumps(content)},
        ],
    }
    record = {"request": body, "response": None}
    try:
        request = urllib.request.Request(
            f"{SERVER}/api/chat", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=120) as stream:
            reply = json.load(stream)
        raw = reply["message"]["content"]
        record.update(raw=raw, input_tokens=reply.get("prompt_eval_count"),
                      output_tokens=reply.get("eval_count"), done_reason=reply.get("done_reason"))
        tokens = record["output_tokens"]
        if reply.get("done_reason") == "stop" and type(tokens) is int and 0 < tokens <= 64:
            value = _parse_model_json(raw)
            if set(value) == {phase} and isinstance(value[phase], str):
                record["response"] = value[phase]
    except (OSError, KeyError, ValueError, TypeError) as exc:
        record["failure"] = f"{type(exc).__name__}: {exc}"
    return record


def measure(binary: Path, configs: tuple, sizes: tuple, pairs: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for i in range(pairs):
        schedule = [(n, c) for n in sizes for c in configs]
        rng.shuffle(schedule)
        for n, c in schedule:
            elapsed = _run_binary(binary, c, n)
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise ValueError(f"invalid timing for {n}, {c}")
            rows.append({"pair": i, "size": n, "config": c, "us": elapsed, "correct": True})
    return rows


def evaluator(rows: list[dict], sizes: tuple, seed: int):
    table: dict = {}
    for row in rows:
        elapsed = row["us"]
        if not row["correct"] or not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("invalid correctness or timing receipt")
        samples = table.setdefault((row["size"], tuple(row["config"])), {})
        if row["pair"] in samples:
            raise ValueError("duplicate timing pair")
        samples[row["pair"]] = elapsed

    @lru_cache(maxsize=None)
    def versus(parent: tuple, probe: tuple) -> list[dict]:
        results = []
        for n in sizes:
            a, b = table[n, parent], table[n, probe]
            if set(a) != set(b) or len(a) < 2:
                raise ValueError("timing samples are not paired")
            logs = [math.log(a[i] / b[i]) for i in sorted(a)]
            low, high = _bootstrap_mean_ci(logs, seed=seed ^ n, draws=3000)
            results.append({
                "size": n, "parent_median_us": statistics.median(a.values()),
                "probe_median_us": statistics.median(b.values()),
                "speedup": math.exp(statistics.mean(logs)), "lower95": math.exp(low),
                "upper95": math.exp(high),
            })
        return results

    return versus


def qualifies(effects: list[dict], threshold: float = GAIN) -> bool:
    return bool(effects) and all(r["lower95"] > threshold for r in effects)


def robust_loss(effects: list[dict]) -> bool:
    return any(r["upper95"] < 1 / GAIN for r in effects)


def calibration(task: dict, compare) -> dict:
    candidates = [compare(task["parent"], c) for c in task["menu"] if c != task["parent"]]
    if any(qualifies(e, HEADROOM) for e in candidates):
        category = "headroom"
    elif all(any(r["upper95"] <= HEADROOM for r in e) for e in candidates):
        category = "low_headroom"
    else:
        category = "inconclusive"
    return {"cell_class": category, "expected": task["expected"], "all_candidate_effects": [
        {"config": config, "effects": compare(task["parent"], config)}
        for config in task["menu"] if config != task["parent"]
    ]}


def score_trial(selected: tuple | None, deployment: str | None, search: list[dict], held: list[dict]) -> dict:
    """Unmeasured/invalid decisions fall back; failures are kept in denominators."""
    promote = selected is not None and qualifies(search)
    accepted = selected is not None and deployment == "probe"
    validated = selected is not None and qualifies(held)
    return {
        "valid_probe": selected is not None, "search_gate_pass": promote,
        "heldout_probe_win": validated, "gated_deploy_probe": promote,
        "gated_heldout_win": promote and validated,
        "gated_heldout_loss": promote and robust_loss(held),
        "model_deploy_probe": accepted,
        "model_heldout_win": accepted and validated,
        "model_heldout_loss": accepted and robust_loss(held),
        "model_bypassed_search_gate": accepted and not promote,
        "model_declined_gate_positive": promote and not accepted,
        "model_deploy_valid": deployment in ("parent", "probe"),
    }


def run(args) -> None:
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = ROOT / "examples/performance_evolution/transpose_probe.cu"
    binaries = {"elementwise": DEFAULT_SOURCE / "mapping_factorial", "transpose": out / "transpose"}
    archived = json.loads((DEFAULT_SOURCE / "experiment.json").read_text())
    if sha256_file(binaries["elementwise"]) != archived["binary_sha256"]:
        raise RuntimeError("archived binary digest mismatch")
    compile_cmd = ["nvcc", "-O3", f"-arch={args.arch}", str(source), "-o", str(binaries["transpose"])]
    subprocess.run(compile_cmd, check=True, timeout=90)
    digest = _ollama_model_digest(args.model)
    fingerprints = {key: sha256_file(p) for key, p in binaries.items()}
    specs = {name: {**spec, "menu": list(spec["menu"].items())} for name, spec in TASKS.items()}
    _write_json(out / "protocol.json", {
        "schema": "routeinfra.cuda-probe-deploy.v1", "tasks": specs,
        "model": args.model, "model_digest": digest, "binary_sha256": fingerprints,
        "runner_sha256": sha256_file(Path(__file__)), "transpose_source_sha256": sha256_file(source),
        "timing_runner_sha256": sha256_file(Path(__file__).with_name("run_cuda_feedback_presentation.py")),
        "compile_cmd": compile_cmd, "seed": args.seed, "blocks_per_cell": args.blocks,
        "pairs": args.pairs, "arms": ARMS, "promotion_threshold": GAIN,
        "calibration_threshold": HEADROOM, "headroom_policy": "fixed cells; never reselect after calibration",
        "probe_budget": "one distinct candidate per arm/block, identical repeats; shared cached search receipt per task/candidate",
        "control": "always retain parent; never counts as a discovery",
    })
    call_log = out / "calls.jsonl"
    observations = {}
    all_trials = []
    calibrations = {}
    print("Independent calibration: same task parents as decision replay, disjoint dimensions.", flush=True)
    for index, (name, task) in enumerate(TASKS.items()):
        seed = args.seed + index * 10_007
        binary = binaries[name]
        rows = measure(binary, tuple(task["menu"]), task["calibration"], args.pairs, seed)
        _write_json(out / f"{name}-calibration.json", rows)
        cell = calibration(task, evaluator(rows, task["calibration"], seed))
        calibrations[name] = cell
        print(f"{name}: {cell['cell_class']} (predeclared {task['expected']})", flush=True)
    _write_json(out / "calibration.json", calibrations)
    if any(c["cell_class"] != c["expected"] for c in calibrations.values()):
        raise RuntimeError("independent calibration gate failed; no model trials executed")

    for index, (name, task) in enumerate(TASKS.items()):
        binary = binaries[name]
        parent = task["parent"]
        options = [c for c in task["menu"] if c != parent]
        for block in range(args.blocks):
            seed = args.seed + index * 10_007 + 53 * block
            rng = random.Random(seed)
            ids = dict(zip("ABCDEFGHIJKL", rng.sample(options, k=len(options))))
            base = {"workload": task["description"], "search_dimension": task["search"],
                    "known_correct_parent": task["menu"][parent]}
            proposal = query(args.model, "probe", {**base, "unmeasured_menu": {
                label: task["menu"][c] for label, c in ids.items()
            }}, seed)
            _jsonl_append(call_log, {"cell": name, "block": block, "phase": "probe", **proposal})
            selected = {"llm_probe": ids.get(proposal["response"]),
                        "random_probe": rng.choice(options), "heuristic_probe": task["heuristic"]}
            for arm in rng.sample(ARMS, k=len(ARMS)):
                probe = selected[arm]
                effects = []
                decision = None
                if probe is not None:
                    key = (name, probe)
                    if key not in observations:
                        rows = measure(binary, (parent, probe), (task["search"],), args.pairs,
                                       args.seed + index * 107 + options.index(probe))
                        effects = evaluator(rows, (task["search"],), args.seed)(parent, probe)
                        observations[key] = effects
                        _jsonl_append(out / "search_receipts.jsonl", {
                            "cell": name, "probe": probe, "rows": rows, "effects": effects,
                        })
                    effects = observations[key]
                    call = query(args.model, "deploy", {
                        **base, "probe": task["menu"][probe], "correctness": "exact output passed",
                        "one_probe_receipt": effects[0],
                        "machine_measured_gate": "clear win" if qualifies(effects) else "no clear win",
                        "threshold_parent_latency_over_probe_latency": GAIN,
                    }, seed)
                    _jsonl_append(call_log, {"cell": name, "block": block,
                                             "phase": "deploy", "arm": arm, **call})
                    decision = call["response"]
                row = {"cell": name, "block": block, "arm": arm, "probe": probe,
                       "model_deployment": decision, "search": effects}
                all_trials.append(row)
                _jsonl_append(out / "decisions.jsonl", row)
            print(f"{name} {block + 1}/{args.blocks}: probes {selected}", flush=True)

    _write_json(out / "frozen_decisions.json", all_trials)
    if _ollama_model_digest(args.model) != digest or any(
        sha256_file(p) != fingerprints[key] for key, p in binaries.items()
    ):
        raise RuntimeError("artifact identity changed during decisions")
    print("Decisions frozen; evaluating all candidates on sealed holdout dimensions.", flush=True)
    results = {}
    for index, (name, task) in enumerate(TASKS.items()):
        seed = args.seed + 50021 + index
        rows = measure(binaries[name], tuple(task["menu"]), task["holdout"], args.pairs, seed)
        _write_json(out / f"{name}-holdout.json", rows)
        compare = evaluator(rows, task["holdout"], seed)
        parent = task["parent"]
        cell_trials = [r for r in all_trials if r["cell"] == name]
        for row in cell_trials:
            held = compare(parent, row["probe"]) if row["probe"] is not None else []
            row["holdout"] = held
            row["score"] = score_trial(row["probe"], row["model_deployment"], row["search"], held)
        results[name] = {
            "heldout_executions": len(rows), "calibration_class": calibrations[name]["cell_class"],
            "arms": {arm: {"scheduled": args.blocks, **{
                key: sum(r["score"][key] for r in cell_trials if r["arm"] == arm)
                for key in cell_trials[0]["score"]
            }} for arm in ARMS},
            "always_retain_parent": {"scheduled": args.blocks, "heldout_win": 0, "heldout_loss": 0},
            "all_heldout_effects": [{"candidate": c, "effects": compare(parent, c)}
                                    for c in task["menu"] if c != parent],
            "trials": cell_trials,
        }
        print(f"{name}: {results[name]['arms']}", flush=True)
    _write_json(out / "results.json", results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--arch", default="sm_120")
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--pairs", type=int, default=12)
    args = parser.parse_args()
    if args.blocks < 1 or args.pairs < 2:
        parser.error("require at least one decision block and two timing pairs")
    run(args)


if __name__ == "__main__":
    main()
