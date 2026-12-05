#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Post-hoc factor-value decomposition of the CUDA attention 2x2 receipts."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cell(rows: list[dict[str, Any]], mode: str, backend: str) -> dict[tuple[int, int], float]:
    values: dict[tuple[int, int], float] = {}
    for row in rows:
        if row["mode"] != mode:
            continue
        samples = [
            sample["us"]
            for sample in row["held"]["samples"]
            if sample["config"] == [backend] and sample["correct"]
        ]
        if not samples:
            raise ValueError(f"missing correct holdout samples: {mode=} {backend=} {row['size']=}")
        key = (int(row["size"]), int(row["seed"]))
        if key in values:
            raise ValueError(f"duplicate holdout cell: {key=} {mode=} {backend=}")
        values[key] = statistics.median(samples)
    return values


def audit(run_dir: Path) -> dict[str, Any]:
    holdout_path = run_dir / "holdout.json"
    search_path = run_dir / "search.json"
    protocol_path = run_dir / "protocol.json"
    holdout = json.loads(holdout_path.read_text(encoding="utf-8"))
    search = json.loads(search_path.read_text(encoding="utf-8"))
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))

    reuse = int(protocol["reuse"])
    if reuse <= 0:
        raise ValueError("protocol reuse must be positive")
    if holdout["gpu_uuid"] != search["gpu_uuid"]:
        raise ValueError("search and holdout receipts have different GPU fingerprints")

    cells = {
        (mode, backend): _cell(holdout["rows"], mode, backend)
        for mode in ("eager", "graph")
        for backend in ("flash", "cudnn")
    }
    key_sets = [set(values) for values in cells.values()]
    if not key_sets or any(keys != key_sets[0] for keys in key_sets[1:]):
        raise ValueError("the four backend × invocation-policy cells are not paired")
    keys = sorted(key_sets[0])
    if not keys:
        raise ValueError("no paired holdout contexts")

    captures: dict[tuple[int, int, str], float] = {}
    for row in search["rows"]:
        if row["mode"] != "graph":
            continue
        key = (int(row["size"]), int(row["seed"]))
        for backend, elapsed in row["capture_s"].items():
            captures[key[0], key[1], backend] = float(elapsed)

    # Positive values mean lower latency than the common Flash/eager parent.
    per_context: list[dict[str, Any]] = []
    for key in keys:
        base = cells["eager", "flash"][key]
        operator_gain = base - cells["eager", "cudnn"][key]
        invocation_gain = base - cells["graph", "flash"][key]
        combined_gain = base - cells["graph", "cudnn"][key]
        capture_flash = captures.get((*key, "flash"))
        capture_cudnn = captures.get((*key, "cudnn"))
        if capture_flash is None or capture_cudnn is None:
            raise ValueError(f"missing graph capture receipts for {key=}")
        operator_gross_s = operator_gain * reuse / 1e6
        invocation_gross_s = invocation_gain * reuse / 1e6
        combined_gross_s = combined_gain * reuse / 1e6
        per_context.append({
            "size": key[0],
            "seed": key[1],
            "operator_switch_gain_us": operator_gain,
            "invocation_switch_gain_us": invocation_gain,
            "combined_switch_gain_us": combined_gain,
            "operator_invocation_interaction_us": combined_gain - operator_gain - invocation_gain,
            "operator_gross_reuse_s": operator_gross_s,
            "invocation_gross_reuse_s": invocation_gross_s,
            "invocation_capture_cost_s": capture_flash,
            "invocation_net_reuse_s": invocation_gross_s - capture_flash,
            "combined_gross_reuse_s": combined_gross_s,
            "combined_capture_cost_s": capture_cudnn,
            "combined_net_reuse_s": combined_gross_s - capture_cudnn,
        })

    def summarize(field: str) -> dict[str, float | int]:
        vals = [float(row[field]) for row in per_context]
        return {
            "contexts": len(vals),
            "mean": statistics.mean(vals),
            "median": statistics.median(vals),
            "positive_contexts": sum(value > 0 for value in vals),
        }

    return {
        "schema": "routeinfra.cuda-attention-factor-value-posthoc.v1",
        "analysis_status": "post_hoc_exploratory_reanalysis",
        "common_parent": {"backend": "flash", "invocation_policy": "eager"},
        "reuse_assumption": reuse,
        "paired_contexts": len(keys),
        "gpu_uuid": holdout["gpu_uuid"],
        "factors": {
            "operator_variant_only": summarize("operator_switch_gain_us"),
            "invocation_policy_only": summarize("invocation_switch_gain_us"),
            "combined_operator_and_invocation": summarize("combined_switch_gain_us"),
            "operator_invocation_interaction": summarize("operator_invocation_interaction_us"),
            "invocation_only_net_of_graph_capture": summarize("invocation_net_reuse_s"),
            "combined_net_of_graph_capture": summarize("combined_net_reuse_s"),
        },
        "per_context": per_context,
        "input_sha256": {
            "protocol.json": _sha256(protocol_path),
            "search.json": _sha256(search_path),
            "holdout.json": _sha256(holdout_path),
        },
        "interpretation_limits": [
            "This reuses the v6 holdout after the original analysis and is not an independent confirmatory test.",
            "The 512000 reuse horizon is an assumed scenario, not observed production reuse.",
            "The factor interaction is descriptive for this GPU, operator, shape set, dtype, and invocation setup.",
            "This does not compare factor-first against flat probe selection and includes no LLM decisions.",
            "Capture debit uses measured CUDA Graph construction time; other deployment and lifecycle costs are excluded.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.run_dir)
    output = args.output or args.run_dir / "factor_value_posthoc.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result["factors"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
