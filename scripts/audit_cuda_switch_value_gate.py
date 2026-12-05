#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Shape-cluster bootstrap audit for the row-max value-gate experiment."""
from __future__ import annotations

import argparse
import json
import random
import statistics as stats
from pathlib import Path

ARMS = ("incumbent_only", "optimistic_gate", "calibrated_ev_gate")
DRAWS = 20_000
SEED = 0


def quantiles(values: list[float]) -> tuple[float, float]:
    ordered = sorted(values)
    return ordered[int(0.025 * len(ordered))], ordered[int(0.975 * len(ordered)) - 1]


def audit(path: Path) -> dict:
    rows = json.loads(path.read_text())
    shapes = sorted({r["size"] for r in rows})
    by_arm_shape = {
        arm: {
            shape: stats.mean(
                r["incremental_net_s"] * 1000
                for r in rows if r["arm"] == arm and r["size"] == shape
            )
            for shape in shapes
        }
        for arm in ARMS
    }
    rng = random.Random(SEED)
    result = {"draws": DRAWS, "seed": SEED, "cluster": "distinct input size", "shapes": len(shapes)}
    for arm in ARMS:
        observed = list(by_arm_shape[arm].values())
        draws = [stats.mean(rng.choice(observed) for _ in shapes) for _ in range(DRAWS)]
        lo, hi = quantiles(draws)
        result[arm] = {"mean_ms": stats.mean(observed), "bootstrap95_ms": [lo, hi]}

    paired = {
        shape: by_arm_shape["calibrated_ev_gate"][shape]
        - by_arm_shape["optimistic_gate"][shape]
        for shape in shapes
    }
    observed = list(paired.values())
    draws = [stats.mean(rng.choice(observed) for _ in shapes) for _ in range(DRAWS)]
    lo, hi = quantiles(draws)
    result["calibrated_minus_optimistic_ms"] = {
        "mean_ms": stats.mean(observed), "bootstrap95_ms": [lo, hi],
    }
    remaining = [v for shape, v in by_arm_shape["calibrated_ev_gate"].items() if shape != 2913]
    result["calibrated_excluding_2913_ms"] = stats.mean(remaining)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.audit), indent=2, sort_keys=True))
