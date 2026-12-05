#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exploratory paired replay: flat probe choice versus SPARK-style factor-first.

The local model sees calibration receipts only. Its selected probe is replayed
against existing search receipts; a deterministic selector then chooses a
deployment using the updated per-shape estimates. Existing holdout receipts are
used only after decisions are frozen. Since this holdout was used before, this
is not an independent confirmation experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


CELLS = (
    ("eager", "flash"),
    ("eager", "cudnn"),
    ("graph", "flash"),
    ("graph", "cudnn"),
)
PROBES = {
    "operator_eager": {
        "factor": "operator_variant",
        "description": "Compare Flash and cuDNN while holding eager fixed.",
        "modes": ("eager",),
        "cells": (("eager", "flash"), ("eager", "cudnn")),
        "capture_backends": (),
    },
    "operator_graph": {
        "factor": "operator_variant",
        "description": "Compare Flash and cuDNN while holding CUDA Graph fixed.",
        "modes": ("graph",),
        "cells": (("graph", "flash"), ("graph", "cudnn")),
        "capture_backends": ("flash", "cudnn"),
    },
    "invocation_flash": {
        "factor": "invocation_policy",
        "description": "Compare eager and CUDA Graph while holding Flash fixed.",
        "modes": ("eager", "graph"),
        "cells": (("eager", "flash"), ("graph", "flash")),
        "capture_backends": ("flash",),
    },
    "invocation_cudnn": {
        "factor": "invocation_policy",
        "description": "Compare eager and CUDA Graph while holding cuDNN fixed.",
        "modes": ("eager", "graph"),
        "cells": (("eager", "cudnn"), ("graph", "cudnn")),
        "capture_backends": ("cudnn",),
    },
}
FACTORS = {
    factor: tuple(probe_id for probe_id, probe in PROBES.items()
                  if probe["factor"] == factor)
    for factor in sorted({probe["factor"] for probe in PROBES.values()})
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _median_config(row: dict[str, Any], stage: str, backend: str) -> float:
    values = [
        float(sample["us"])
        for sample in row[stage]["samples"]
        if sample["config"] == [backend] and sample.get("correct") is True
    ]
    if not values:
        raise ValueError(f"missing correct {stage} samples for {backend}")
    return statistics.median(values)


def _calibration_profiles(rows: list[dict[str, Any]]) -> dict[tuple[int, int, str], dict[str, Any]]:
    result = {}
    for row in rows:
        mode = str(row["mode"])
        result[(int(row["size"]), int(row["seed"]), mode)] = {
            "cells": {
                (mode, "flash"): _median_config(row, "short", "flash"),
                (mode, "cudnn"): _median_config(row, "short", "cudnn"),
            },
            "short_wall_s": float(row["short"]["wall_s"]),
            "capture_s": {
                backend: float(value)
                for backend, value in row.get("capture_s", {}).items()
            },
        }
    return result


def _nearest_cell(
    profiles: dict[tuple[int, int, str], dict[str, Any]],
    size: int,
    cell: tuple[str, str],
) -> float:
    mode, _backend = cell
    available = sorted({key[0] for key in profiles if key[2] == mode})
    nearest = sorted(available, key=lambda candidate: (abs(candidate - size), candidate))[:2]
    values = [
        profile["cells"][cell]
        for (candidate, _seed, candidate_mode), profile in profiles.items()
        if candidate in nearest and candidate_mode == mode
    ]
    if not values:
        raise ValueError(f"no calibration values for {cell} near size {size}")
    return statistics.median(values)


def _history_summary(
    profiles: dict[tuple[int, int, str], dict[str, Any]]
) -> dict[str, dict[str, float | int]]:
    pairs: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}
    for (size, seed, mode), profile in profiles.items():
        pairs.setdefault((size, seed), {})[mode] = profile
    contrasts: dict[str, list[float]] = {probe_id: [] for probe_id in PROBES}
    for modes in pairs.values():
        if set(modes) != {"eager", "graph"}:
            continue
        cells = {
            ("eager", backend): modes["eager"]["cells"][("eager", backend)]
            for backend in ("flash", "cudnn")
        }
        cells.update({
            ("graph", backend): modes["graph"]["cells"][("graph", backend)]
            for backend in ("flash", "cudnn")
        })
        for probe_id, probe in PROBES.items():
            left, right = probe["cells"]
            contrasts[probe_id].append(cells[left] - cells[right])
    return {
        probe_id: {
            "calibration_contexts": len(values),
            "median_contrast_us": statistics.median(values),
            "left_cell_faster_contexts": sum(value < 0 for value in values),
        }
        for probe_id, values in contrasts.items()
    }


def _action_menu(
    profiles: dict[tuple[int, int, str], dict[str, Any]],
    queue: tuple[int, ...],
) -> dict[str, dict[str, Any]]:
    menu = {}
    for probe_id, probe in PROBES.items():
        estimates = []
        estimated_cost = 0.0
        for size in queue:
            left, right = probe["cells"]
            estimates.append(
                _nearest_cell(profiles, size, left)
                - _nearest_cell(profiles, size, right)
            )
            for mode in probe["modes"]:
                local = [
                    row for (candidate, _seed, candidate_mode), row in profiles.items()
                    if candidate_mode == mode
                    and candidate == min(
                        {key[0] for key in profiles if key[2] == mode},
                        key=lambda value: (abs(value - size), value),
                    )
                ]
                estimated_cost += statistics.median(row["short_wall_s"] for row in local)
        menu[probe_id] = {
            "factor_id": probe["factor"],
            "description": probe["description"],
            "calibration_median_left_minus_right_us": statistics.median(estimates),
            "estimated_short_probe_wall_s": estimated_cost,
            "measured_cells": [list(cell) for cell in probe["cells"]],
        }
    return menu


def _prompt(
    *,
    protocol: str,
    queue: tuple[int, ...],
    reuse: int,
    history: dict[str, dict[str, float | int]],
    menu: dict[str, dict[str, Any]],
) -> str:
    rule = {
        "flat": "Choose a probe_action_id directly from the full menu, or stop.",
        "factor_first": (
            "First choose factor_id, then choose one probe_action_id under that "
            "factor, or stop. Do not choose an action from another factor."
        ),
    }[protocol]
    payload = {
        "task": (
            "Select one next measurement probe for CUDA attention. A probe only "
            "measures the listed contrast; it does not authorize deployment. "
            "Afterward a fixed evaluator will update its estimates and choose "
            "the fastest predicted configuration. Use calibration evidence only. "
            "Return JSON with factor_id, probe_action_id, decision; no rationale."
        ),
        "target_shapes": list(queue),
        "reuse_per_shape": reuse,
        "calibration_history": history,
        "factors": {
            factor: list(probe_ids) for factor, probe_ids in FACTORS.items()
        },
        "probe_menu": menu,
        "selection_rule": rule,
        "stop_action": {
            "factor_id": "none",
            "probe_action_id": "stop",
            "decision": "stop",
        },
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _output_schema(protocol: str) -> dict[str, Any]:
    """Use constrained field order to make the decision hierarchy operational."""
    branches = []
    for probe_id, probe in PROBES.items():
        properties = (
            {
                "factor_id": {"const": probe["factor"]},
                "probe_action_id": {"const": probe_id},
                "decision": {"const": "probe"},
            }
            if protocol == "factor_first"
            else {
                "probe_action_id": {"const": probe_id},
                "factor_id": {"const": probe["factor"]},
                "decision": {"const": "probe"},
            }
        )
        branches.append({
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        })
    stop_properties = (
        {
            "factor_id": {"const": "none"},
            "probe_action_id": {"const": "stop"},
            "decision": {"const": "stop"},
        }
        if protocol == "factor_first"
        else {
            "probe_action_id": {"const": "stop"},
            "factor_id": {"const": "none"},
            "decision": {"const": "stop"},
        }
    )
    branches.append({
        "type": "object",
        "properties": stop_properties,
        "required": list(stop_properties),
        "additionalProperties": False,
    })
    return {"oneOf": branches}


def _query_ollama(
    endpoint: str, model: str, prompt: str, seed: int, protocol: str
) -> dict[str, Any]:
    body = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": _output_schema(protocol),
        "options": {"temperature": 0, "seed": seed, "num_predict": 96},
    }).encode()
    request = urllib.request.Request(
        endpoint.rstrip("/") + "/api/generate",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            result = json.loads(response.read().decode())
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Ollama request failed: {exc}") from exc
    result["client_wall_s"] = time.perf_counter() - started
    return result


def _parse_decision(response: dict[str, Any]) -> dict[str, Any]:
    try:
        value = json.loads(response["response"])
    except (KeyError, json.JSONDecodeError):
        value = None
    invalid = {
        "action_id": "stop", "factor_id": "none", "decision": "stop",
        "valid": False, "reason": "invalid_json_or_object",
    }
    if not isinstance(value, dict):
        return invalid
    action = value.get("probe_action_id")
    factor = value.get("factor_id")
    decision = value.get("decision")
    if action == "stop" and factor == "none" and decision == "stop":
        return {
            "action_id": "stop", "factor_id": "none", "decision": "stop",
            "valid": True, "reason": None,
        }
    if action not in PROBES or factor != PROBES[action]["factor"] or decision != "probe":
        return {
            "action_id": "stop", "factor_id": "none", "decision": "stop",
            "valid": False, "reason": "invalid_or_inconsistent_action",
        }
    return {
        "action_id": action, "factor_id": factor, "decision": "probe",
        "valid": True, "reason": None,
    }


def _short_value(row: dict[str, Any], backend: str) -> float:
    return _median_config(row, "short", backend)


def _evaluate_decision(
    action_id: str,
    *,
    queue: tuple[int, ...],
    seed: int,
    calibration_profiles: dict[tuple[int, int, str], dict[str, Any]],
    search_rows: list[dict[str, Any]],
    holdout_rows: list[dict[str, Any]],
    reuse: int,
) -> dict[str, Any]:
    if action_id == "stop":
        return {
            "deployment_by_size": {str(size): ["eager", "flash"] for size in queue},
            "gross_vs_eager_flash_s": 0.0,
            "probe_s": 0.0,
            "confirmation_s": 0.0,
            "capture_s": 0.0,
            "net_s": 0.0,
            "correct": True,
        }

    probe = PROBES[action_id]
    search = {(int(r["size"]), int(r["seed"]), r["mode"]): r for r in search_rows}
    held = {(int(r["size"]), int(r["seed"]), r["mode"]): r for r in holdout_rows}
    deployment: dict[int, tuple[str, str]] = {}
    probe_cost = confirm_cost = capture_cost = gross = 0.0
    all_correct = True

    for size in queue:
        estimates = {
            cell: _nearest_cell(calibration_profiles, size, cell) for cell in CELLS
        }
        for mode in probe["modes"]:
            receipt = search[size, seed, mode]
            probe_cost += float(receipt["short"]["wall_s"])
            all_correct &= all(
                sample.get("correct") is True for sample in receipt["short"]["samples"]
            )
        # A contrast probe observes both cells. Update only the cells it measured.
        for mode, backend in probe["cells"]:
            receipt = search[size, seed, mode]
            estimates[(mode, backend)] = _short_value(receipt, backend)
        for backend in probe["capture_backends"]:
            capture_cost += float(search[size, seed, "graph"]["capture_s"][backend])

        chosen = min(CELLS, key=lambda cell: (estimates[cell], CELLS.index(cell)))
        deployment[size] = chosen
        mode, backend = chosen
        receipt = held[size, seed, mode]
        baseline_receipt = held[size, seed, "eager"]
        base_us = _median_config(baseline_receipt, "held", "flash")
        chosen_us = _median_config(receipt, "held", backend)
        gross += (base_us - chosen_us) * reuse / 1_000_000
        all_correct &= all(
            sample.get("correct") is True for sample in receipt["held"]["samples"]
        )
        full_receipt = search[size, seed, mode]
        confirm_cost += float(full_receipt["full"]["wall_s"])
        all_correct &= all(
            sample.get("correct") is True for sample in full_receipt["full"]["samples"]
        )
        if mode == "graph" and backend not in probe["capture_backends"]:
            capture_cost += float(full_receipt["capture_s"][backend])

    net = gross - probe_cost - confirm_cost - capture_cost
    return {
        "deployment_by_size": {
            str(size): list(cell) for size, cell in deployment.items()
        },
        "gross_vs_eager_flash_s": gross,
        "probe_s": probe_cost,
        "confirmation_s": confirm_cost,
        "capture_s": capture_cost,
        "net_s": net,
        "correct": bool(all_correct),
    }


def _bootstrap_paired(rows: list[dict[str, Any]], draws: int = 20_000) -> list[float]:
    by_queue: dict[int, list[float]] = {}
    for row in rows:
        by_queue.setdefault(int(row["queue"]), []).append(float(row["difference_net_s"]))
    means = [statistics.mean(values) for values in by_queue.values()]
    if not means:
        return [0.0, 0.0]
    rng = random.Random(20261204)
    samples = sorted(statistics.mean(rng.choices(means, k=len(means))) for _ in range(draws))
    return [samples[int(.025 * draws)], samples[int(.975 * draws) - 1]]


def _model_digest(endpoint: str, model: str) -> str | None:
    request = urllib.request.Request(endpoint.rstrip("/") + "/api/tags")
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            tags = json.loads(response.read().decode()).get("models", [])
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None
    for item in tags:
        if item.get("name") == model:
            return item.get("digest")
    return None


def run(*, run_dir: Path, output_dir: Path, model: str, endpoint: str) -> dict[str, Any]:
    protocol_path = run_dir / "protocol.json"
    calibration_path = run_dir / "calibration.json"
    search_path = run_dir / "search.json"
    holdout_path = run_dir / "holdout.json"
    protocol, calibration, search, holdout = (
        _load(path) for path in (protocol_path, calibration_path, search_path, holdout_path)
    )
    if not (calibration["gpu_uuid"] == search["gpu_uuid"] == holdout["gpu_uuid"]):
        raise ValueError("receipt GPU fingerprints differ")
    if protocol["gpu"].find(calibration["gpu_uuid"]) < 0:
        raise ValueError("protocol and receipt GPU fingerprints differ")
    reuse = int(protocol["reuse"])
    profiles = _calibration_profiles(calibration["rows"])
    history = _history_summary(profiles)
    queues = [tuple(int(size) for size in queue) for queue in protocol["queues"]]
    seeds = tuple(int(value) for value in protocol["evaluation_seeds"])
    tasks = [
        (queue_id, seed, queue)
        for queue_id, queue in enumerate(queues)
        for seed in seeds
    ]
    output_dir.mkdir(parents=True, exist_ok=False)
    digest = _model_digest(endpoint, model)
    print(
        f"Paired exploratory replay: {len(tasks)} task pairs, 2 local-model calls per pair; "
        "holdout is evaluator-only and previously analyzed.",
        flush=True,
    )
    records: list[dict[str, Any]] = []
    for index, (queue_id, seed, queue) in enumerate(tasks):
        menu = _action_menu(profiles, queue)
        pair_seed = 510_000 + queue_id * 100 + seed % 97
        pair: dict[str, dict[str, Any]] = {}
        arms = ("flat", "factor_first") if (queue_id + seed) % 2 == 0 else (
            "factor_first", "flat"
        )
        for arm in arms:
            prompt = _prompt(
                protocol=arm, queue=queue, reuse=reuse, history=history, menu=menu
            )
            response = _query_ollama(endpoint, model, prompt, pair_seed, arm)
            decision = _parse_decision(response)
            outcome = _evaluate_decision(
                decision["action_id"],
                queue=queue,
                seed=seed,
                calibration_profiles=profiles,
                search_rows=search["rows"],
                holdout_rows=holdout["rows"],
                reuse=reuse,
            )
            row = {
                "task_id": f"q{queue_id}-s{seed}",
                "queue": queue_id,
                "seed": seed,
                "arm": arm,
                "decision": decision,
                "outcome": outcome,
                "prompt_sha256": "sha256:" + hashlib.sha256(prompt.encode()).hexdigest(),
                "prompt_eval_tokens": int(response.get("prompt_eval_count") or 0),
                "completion_tokens": int(response.get("eval_count") or 0),
                "model_wall_s": float(response["client_wall_s"]),
                "ollama_total_duration_ns": int(response.get("total_duration") or 0),
                "response_sha256": "sha256:" + hashlib.sha256(
                    str(response.get("response", "")).encode()
                ).hexdigest(),
            }
            records.append(row)
            pair[arm] = row
            print(
                f"[{index + 1}/{len(tasks)}] {row['task_id']} {arm}: "
                f"factor={decision['factor_id']} probe={decision['action_id']} "
                f"valid={decision['valid']} net={outcome['net_s']:.4f}s",
                flush=True,
            )

    by_task: dict[str, dict[str, Any]] = {}
    for row in records:
        by_task.setdefault(row["task_id"], {})[row["arm"]] = row
    paired = []
    for task_id, arms in by_task.items():
        if set(arms) != {"flat", "factor_first"}:
            raise ValueError(f"incomplete pair {task_id}")
        flat, hierarchical = arms["flat"], arms["factor_first"]
        paired.append({
            "task_id": task_id,
            "queue": flat["queue"],
            "difference_net_s": hierarchical["outcome"]["net_s"]
            - flat["outcome"]["net_s"],
            "same_probe": hierarchical["decision"]["action_id"]
            == flat["decision"]["action_id"],
            "flat": flat,
            "factor_first": hierarchical,
        })

    def summarize(arm: str) -> dict[str, Any]:
        rows = [row for row in records if row["arm"] == arm]
        return {
            "decisions": len(rows),
            "valid_outputs": sum(row["decision"]["valid"] for row in rows),
            "stops": sum(row["decision"]["action_id"] == "stop" for row in rows),
            "positive_net_decisions": sum(row["outcome"]["net_s"] > 0 for row in rows),
            "mean_net_s": statistics.mean(row["outcome"]["net_s"] for row in rows),
            "mean_probe_s": statistics.mean(row["outcome"]["probe_s"] for row in rows),
            "mean_confirmation_s": statistics.mean(
                row["outcome"]["confirmation_s"] for row in rows
            ),
            "mean_capture_s": statistics.mean(row["outcome"]["capture_s"] for row in rows),
            "mean_model_wall_s": statistics.mean(row["model_wall_s"] for row in rows),
            "mean_prompt_tokens": statistics.mean(
                row["prompt_eval_tokens"] for row in rows
            ),
            "mean_completion_tokens": statistics.mean(
                row["completion_tokens"] for row in rows
            ),
            "selected_probe_counts": {
                probe_id: sum(row["decision"]["action_id"] == probe_id for row in rows)
                for probe_id in (*PROBES, "stop")
            },
        }

    differences = [row["difference_net_s"] for row in paired]
    result = {
        "schema": "routeinfra.cuda-operator-factor-choice-replay.v2",
        "status": "exploratory_replay_not_independent_confirmation",
        "model": model,
        "model_digest": digest,
        "endpoint": endpoint,
        "gpu_uuid": calibration["gpu_uuid"],
        "reuse_per_shape": reuse,
        "design": {
            "tasks": len(tasks),
            "paired_decisions": len(paired),
            "queues": len(queues),
            "seeds": list(seeds),
            "arms": ["flat", "factor_first"],
            "shared_information": (
                "same calibration history, factor/action definitions, candidate "
                "contrasts, target shapes, reuse and output budget"
            ),
            "only_prompt_intervention": "flat selection rule versus factor-first selection rule",
            "decision_input_excludes": ["search.json", "holdout.json"],
            "factor_children": {factor: list(children) for factor, children in FACTORS.items()},
            "both_factors_have_multiple_children": all(
                len(children) > 1 for children in FACTORS.values()
            ),
            "output_budget": "one request per arm/task; temperature=0; num_predict=96",
        },
        "summary": {arm: summarize(arm) for arm in ("flat", "factor_first")},
        "paired_factor_first_minus_flat": {
            "mean_net_s": statistics.mean(differences),
            "median_net_s": statistics.median(differences),
            "positive_tasks": sum(value > 0 for value in differences),
            "negative_tasks": sum(value < 0 for value in differences),
            "ties": sum(value == 0 for value in differences),
            "same_probe_tasks": sum(row["same_probe"] for row in paired),
            "descriptive_queue_bootstrap95_s": _bootstrap_paired(paired),
        },
        "input_sha256": {
            path.name: _sha256(path)
            for path in (protocol_path, calibration_path, search_path, holdout_path)
        },
        "paired_records": paired,
        "limitations": [
            "This is an offline replay over existing receipts, not prospective online probe execution.",
            "The v6 holdout was already analyzed and is not an untouched confirmatory set.",
            "Six queues are the workload clusters; 18 queue/seed pairs are not independent workloads.",
            "Probe and confirmation costs charge whole per-mode campaigns, which measure more than the counterfactual minimum.",
            "The search receipt updates only cells in the selected contrast; deterministic deployment selection is otherwise identical.",
            "Model-serving latency is reported separately from benchmark net value, not converted into GPU time.",
            "Malformed outputs are recorded as invalid and treated as stop; no rationale text is retained.",
        ],
    }
    (output_dir / "decisions.json").write_text(
        json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "report.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("Summary:", json.dumps(result["summary"], sort_keys=True), flush=True)
    print("Paired effect:", json.dumps(result["paired_factor_first_minus_flat"], sort_keys=True))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="qwen2.5-coder:7b")
    parser.add_argument("--endpoint", default="http://127.0.0.1:11434")
    args = parser.parse_args()
    run(
        run_dir=args.run_dir,
        output_dir=args.output_dir,
        model=args.model,
        endpoint=args.endpoint,
    )


if __name__ == "__main__":
    main()
