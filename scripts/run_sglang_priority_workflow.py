#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Confirm a priority action on fresh fixed-tool continuation traces."""

import argparse
import json
from pathlib import Path
from statistics import median

from run_sglang_priority_kv_mechanisms import dump, priority_trial, queue_valid, run
from run_sglang_priority_parity import MODES

FAMILIES = (
    (272, 64, 48, 0.020, 192, 8),
    (448, 88, 56, 0.050, 304, 16),
    (704, 112, 80, 0.080, 416, 24),
)
SLO = {"batch_completion_ms": 4000, "queued_ttft_ms": 1800}
TARGET_MIN_MS = 50
ROLES = {"running0", "running1", "queued", "target", "resume"}


def elapsed_ms(end, start):
    return (end - start) / 1e6


def metrics(arm):
    if set(arm) != ROLES:
        raise ValueError("incomplete workflow")
    start = min(r["submitted_ns"] for r in arm.values())
    end = max(r["completed_ns"] for r in arm.values())
    return {
        "batch_completion_ms": elapsed_ms(end, start),
        "queued_ttft_ms": arm["queued"]["ttft_ms"],
        "target_ttft_ms": arm["target"]["ttft_ms"],
        "target_path_ms": elapsed_ms(arm["resume"]["completed_ns"], arm["target"]["submitted_ns"]),
        "resume_dependency": arm["resume"]["submitted_ns"] >= arm["target"]["completed_ns"],
    }


def audit(keep, priority):
    base, new = metrics(keep), metrics(priority)
    mismatch = sorted(k for k in ROLES if keep[k]["output_digest"] != priority[k]["output_digest"])
    eligible = all(queue_valid(arm) for arm in (keep, priority)) and all(
        row["resume_dependency"] for row in (base, new))
    ordered = (keep["queued"]["first_ns"] < keep["target"]["first_ns"]
               and priority["target"]["first_ns"] < priority["queued"]["first_ns"])
    slow = {name: [k for k, limit in SLO.items() if arm[k] > limit]
            for name, arm in (("keep", base), ("priority", new))}
    savings = base["target_ttft_ms"] - new["target_ttft_ms"]
    path_savings = base["target_path_ms"] - new["target_path_ms"]
    return {"keep": base, "priority": new, "token_mismatch": mismatch, "valid": eligible,
            "changed_order": ordered, "violations": slow, "ttft_savings_ms": savings,
            "path_savings_ms": path_savings,
            "pass": eligible and ordered and not mismatch and not any(slow.values())
            and savings >= TARGET_MIN_MS and path_savings > 0}


def collect(block, port, out):
    pairs = []
    for i, (length, count, stagger, pause, prompt, output) in enumerate(FAMILIES):
        for repeat in range(2):
            order = (10, 0) if (block + i + repeat) % 2 else (0, 10)
            token = 29000 + block * 1024 + i * 64 + repeat * 8
            arms = {p: priority_trial(port, token, length, count, p, stagger,
                                     continuation=(pause, prompt, output)) for p in order}
            pairs.append({"block": block, "family": i, "repeat": repeat, "order": order,
                          "arms": arms, "audit": audit(arms[0], arms[10])})
            dump(out / "pairs.json", pairs)
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18797)
    parser.add_argument("--ready-timeout", type=float, default=120)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True)
    flags = MODES["deterministic_triton_bf16"]
    dump(args.out_dir / "protocol.json", {
        "families": FAMILIES, "slo_ms": SLO, "target_min_savings_ms": TARGET_MIN_MS,
        "required": "valid queue, changed order, parity, both SLOs in both arms, positive target-path savings",
        "blocks": 2, "pairs_per_family_per_block": 2, "dtype": "bfloat16", "flags": flags,
        "continuation": "fixed input following target completion and synthetic tool delay; no KV reuse",
    })
    pairs = []
    for block in range(2):
        print(f"Process block {block}: paired admission with fixed dependent continuation", flush=True)
        pairs.extend(run(args, args.out_dir / f"block-{block}", dtype="bfloat16", extra_args=flags,
                         priority_collect=lambda port, out: collect(block, port, out)))
    summary = []
    for family in range(len(FAMILIES)):
        rows = [p["audit"] for p in pairs if p["family"] == family]
        summary.append({"family": family, "pairs": len(rows), "passed": sum(r["pass"] for r in rows),
                        "mismatched_roles": sum(len(r["token_mismatch"]) for r in rows),
                        "invalid_overlap": sum(not r["valid"] for r in rows),
                        "ttft_savings_ms": median(r["ttft_savings_ms"] for r in rows),
                        "target_path_savings_ms": median(r["path_savings_ms"] for r in rows),
                        "batch_savings_ms": median(r["keep"]["batch_completion_ms"]
                                                    - r["priority"]["batch_completion_ms"] for r in rows),
                        "queued_penalty_ms": median(r["priority"]["queued_ttft_ms"]
                                                    - r["keep"]["queued_ttft_ms"] for r in rows),
                        "slo_passes": {a: sum(not r["violations"][a] for r in rows)
                                       for a in ("keep", "priority")}})
    dump(args.out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
