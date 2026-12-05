#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Audit a calibration-frozen Graph-capture lifetime threshold on held-out traces."""

import argparse
import json
import statistics
from pathlib import Path


DEFAULT_INPUT = Path(
    "benchmark_results/cuda-attention-block-probe-gate-20261204-v5/summary.json"
)
HORIZONS = (1, 2, 4, 8)


def load_cells(path):
    rows = json.loads(path.read_text())
    cells = {}
    for row in rows:
        cells[(row["family"], row["pattern"], row["seed"])] = row
    return cells


def calibration_threshold(cells, calibration_family=0):
    """Smallest reuse horizon where all calibration pairs profitably pass gates."""
    calibration = [
        row for (family, _pattern, _seed), row in cells.items()
        if family == calibration_family
    ]
    if not calibration:
        raise ValueError(f"missing calibration family {calibration_family}")
    for horizon in range(1, 9):
        if all(
            row["contrasts"]["fixed"]["eligible"]
            and row["contrasts"]["fixed"]["reuse_frontier"][horizon - 1][
                "net_saving_s"
            ] > 0
            for row in calibration
        ):
            return horizon
    return None


def evaluate(cells, threshold, heldout_families=(1, 2, 3)):
    output = {"threshold_reuses": threshold, "heldout_families": heldout_families,
              "horizons": {}}
    for horizon in HORIZONS:
        rows = [
            row for (family, _pattern, _seed), row in cells.items()
            if family in heldout_families
        ]
        fixed = [row["contrasts"]["fixed"] for row in rows]
        values = [
            item["reuse_frontier"][horizon - 1]["net_saving_s"]
            for item in fixed
        ]
        graph_decisions = threshold is not None and horizon >= threshold
        selected = [
            value if graph_decisions and item["eligible"] else 0.0
            for value, item in zip(values, fixed)
        ]
        oracle = [
            max(value, 0.0) if item["eligible"] else 0.0
            for value, item in zip(values, fixed)
        ]
        output["horizons"][str(horizon)] = {
            "n_paired_scenarios": len(rows),
            "policy": "fixed_graph" if graph_decisions else "eager",
            "fixed_graph_gate_passes": sum(item["eligible"] for item in fixed),
            "fixed_graph_profitable": sum(
                item["eligible"] and value > 0 for item, value in zip(fixed, values)
            ),
            "fixed_graph_unprofitable": sum(
                item["eligible"] and value <= 0 for item, value in zip(fixed, values)
            ),
            "mean_candidate_net_saving_s": statistics.mean(values),
            "mean_policy_net_saving_s": statistics.mean(selected),
            "mean_oracle_net_saving_s": statistics.mean(oracle),
            "missed_profitable_opportunities": sum(
                value > 0 for value in values
            ) if not graph_decisions else 0,
            "false_graph_choices": sum(
                value <= 0 for value in values
            ) if graph_decisions else 0,
        }
    return output


def audit(path):
    cells = load_cells(path)
    threshold = calibration_threshold(cells)
    result = evaluate(cells, threshold)
    result["input"] = str(path)
    result["calibration"] = {
        "family": 0,
        "n_paired_scenarios": sum(key[0] == 0 for key in cells),
        "frozen_rule": (
            f"capture iff expected reuse horizon >= {threshold}"
            if threshold is not None else "never capture"
        ),
    }
    result["interpretation_boundary"] = (
        "Deterministic post-hoc policy audit over measured paired prefixes; "
        "not an LLM feedback experiment and not independent confirmation."
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.input)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
