#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Queue-cluster bootstrap for the held-out attention backend×mode contrast."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics as stats

from run_cuda_attention_mode_ranking import C, F
from run_cuda_wall_budget_transfer import saving


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(root):
    protocol_path = root / "protocol.json"
    holdout_path = root / "holdout.json"
    protocol = json.loads(protocol_path.read_text())
    holdout = json.loads(holdout_path.read_text())
    by_key = {}
    for row in holdout["rows"]:
        by_key.setdefault((row["size"], row["seed"]), {})[row["mode"]] = row["held"]
    direct = lambda receipt: saving(receipt, configs=((C,), (F,)))
    per_shape = {}
    for (size, seed), modes in by_key.items():
        if set(modes) != {"eager", "graph"}:
            raise ValueError(f"incomplete invocation-policy cells for {size=}, {seed=}")
        per_shape.setdefault(size, {"eager": [], "graph": []})
        per_shape[size]["eager"].append(direct(modes["eager"]))
        per_shape[size]["graph"].append(direct(modes["graph"]))

    shape_rows = []
    for size in sorted(per_shape):
        eager = stats.median(per_shape[size]["eager"])
        graph = stats.median(per_shape[size]["graph"])
        shape_rows.append({
            "size": size,
            "eager_cudnn_minus_flash_us": eager,
            "graph_cudnn_minus_flash_us": graph,
            "difference_in_differences_us": eager - graph,
        })
    queue_for_shape = {n: i for i, queue in enumerate(protocol["queues"]) for n in queue}
    queue_values = [
        stats.mean(row["difference_in_differences_us"] for row in shape_rows
                   if queue_for_shape[row["size"]] == queue_id)
        for queue_id in range(len(protocol["queues"]))
    ]
    rng = random.Random(90210)
    draws = [stats.mean(rng.choices(queue_values, k=len(queue_values))) for _ in range(20_000)]
    draws.sort()
    return {
        "schema": "routeinfra.cuda-attention-factorial-queue-audit.v1",
        "estimand": "(eager cuDNN-minus-Flash latency) - (graph cuDNN-minus-Flash latency)",
        "cluster_unit": "queue; each queue contains four adjacent shapes",
        "queues": len(queue_values),
        "shapes": shape_rows,
        "mean_interaction_us": stats.mean(r["difference_in_differences_us"] for r in shape_rows),
        "descriptive_queue_bootstrap95_us": [draws[int(.025 * len(draws))],
                                              draws[int(.975 * len(draws)) - 1]],
        "input_sha256": {"protocol.json": sha256(protocol_path), "holdout.json": sha256(holdout_path)},
        "warning": "descriptive interval with six queues; do not interpret as broad hardware or workload generalization",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.run)
    output = args.output or args.run / "factorial_queue_audit.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: result[k] for k in
                      ("queues", "mean_interaction_us", "descriptive_queue_bootstrap95_us")},
                     indent=2))
