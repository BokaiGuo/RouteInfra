#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Shape-cluster bootstrap for the CUDA support-shift experiment."""
from __future__ import annotations

import argparse
import json
import random
import statistics as stats
from pathlib import Path

ARMS = (
    "incumbent_only",
    "optimistic_gate",
    "raw_ev_extrapolation",
    "support_aware_ev_gate",
)
DRAWS = 20_000
SEED = 0


def interval(samples: list[float]) -> list[float]:
    values = sorted(samples)
    return [
        values[int(0.025 * len(values))],
        values[int(0.975 * len(values)) - 1],
    ]


def audit(path: Path) -> dict:
    rows = json.loads(path.read_text())
    shapes = sorted({row["size"] for row in rows})
    per_arm_shape = {
        arm: {
            shape: stats.mean(
                row["incremental_net_s"] * 1000
                for row in rows if row["arm"] == arm and row["size"] == shape
            )
            for shape in shapes
        }
        for arm in ARMS
    }
    rng = random.Random(SEED)
    result = {
        "draws": DRAWS,
        "seed": SEED,
        "cluster": "distinct input size",
        "shapes": len(shapes),
        "scenario_rows_per_arm": len(rows) // len(ARMS),
    }
    bootstraps = {}
    for arm in ARMS:
        values = list(per_arm_shape[arm].values())
        bootstraps[arm] = [
            stats.mean(rng.choice(values) for _ in shapes)
            for _ in range(DRAWS)
        ]
        result[arm] = {
            "mean_ms": stats.mean(values),
            "bootstrap95_ms": interval(bootstraps[arm]),
        }
    for left, right in (
        ("raw_ev_extrapolation", "incumbent_only"),
        ("support_aware_ev_gate", "incumbent_only"),
        ("support_aware_ev_gate", "optimistic_gate"),
    ):
        paired = [
            per_arm_shape[left][shape] - per_arm_shape[right][shape]
            for shape in shapes
        ]
        draws = [
            stats.mean(rng.choice(paired) for _ in shapes)
            for _ in range(DRAWS)
        ]
        result[f"{left}_minus_{right}_ms"] = {
            "mean_ms": stats.mean(paired),
            "bootstrap95_ms": interval(draws),
        }
    result["paying_opportunities"] = sum(
        row["paying_switch_opportunity"]
        for row in rows if row["arm"] == "incumbent_only"
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.audit), indent=2, sort_keys=True))
