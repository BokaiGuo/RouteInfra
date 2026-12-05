#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Replay equal and elevated priorities twice per input and execution mode."""

import argparse
import json
from pathlib import Path
from statistics import median

from run_sglang_priority_kv_mechanisms import dump, priority_trial, queue_valid, run

FAMILIES = ((384, 128), (576, 160))
TRIALS = (0, 1, 6, 7)
ORDERS = ((0, 10, 10, 0), (10, 0, 0, 10))
MODES = {
    "default": (),
    "deterministic_triton": ("--attention-backend", "triton", "--enable-deterministic-inference"),
    "deterministic_flashinfer": ("--attention-backend", "flashinfer", "--enable-deterministic-inference"),
    "deterministic_flashinfer_bf16": ("--attention-backend", "flashinfer", "--enable-deterministic-inference"),
    "deterministic_triton_bf16": ("--attention-backend", "triton", "--enable-deterministic-inference"),
}


def dtype_for(mode):
    return "bfloat16" if mode.endswith("_bf16") else "float16"


def collect(port, out):
    states = []
    for family, (length, count) in enumerate(FAMILIES):
        for i, trial in enumerate(TRIALS):
            order = ORDERS[i % 2]
            root = 17000 + family * 1024 + trial * 16
            replays = [{"priority": p, "requests": priority_trial(port, root, length, count, p, 64)}
                       for p in order]
            states.append({"family": family, "trial": trial, "replays": replays})
            dump(out / "replays.json", states)
    return states


def summarize(states):
    roles = ("running0", "running1", "queued", "target")
    same = {str(p): dict.fromkeys(roles, 0) for p in (0, 10)}
    cross = dict.fromkeys(roles, 0)
    stable_cross = dict.fromkeys(roles, 0)
    effects = []
    valid, reordered = 0, 0
    for state in states:
        replays = state["replays"]
        arms = {p: [r["requests"] for r in replays if r["priority"] == p] for p in (0, 10)}
        if len(replays) != 4 or any(len(r) != 2 for r in arms.values()):
            raise ValueError("every state requires two observations per priority")
        valid += sum(queue_valid(r["requests"]) for r in replays)
        reordered += all(
            (r["requests"]["target"]["first_ns"] < r["requests"]["queued"]["first_ns"])
            == (r["priority"] == 10) for r in replays
        )
        for role in roles:
            digests = {p: {r[role]["output_digest"] for r in rows} for p, rows in arms.items()}
            for p, values in digests.items():
                same[str(p)][role] += len(values) == 2
            cross[role] += len(digests[0] | digests[10]) > 1
            stable_cross[role] += (len(digests[0]) == len(digests[10]) == 1
                                   and digests[0] != digests[10])
        effects.append({
            "family": state["family"], "trial": state["trial"],
            "target_savings_ms": median(r["target"]["ttft_ms"] for r in arms[0])
            - median(r["target"]["ttft_ms"] for r in arms[10]),
            "competitor_penalty_ms": median(r["queued"]["ttft_ms"] for r in arms[10])
            - median(r["queued"]["ttft_ms"] for r in arms[0]),
        })
    return {"states": len(states), "valid_overlap_replays": valid, "reordered_states": reordered,
            "within_priority_disagreements": same, "any_disagreement": cross,
            "stable_cross_priority_disagreements": stable_cross, "effects": effects}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18797)
    parser.add_argument("--ready-timeout", type=float, default=120)
    parser.add_argument("--mode", choices=MODES, nargs="+", default=("default", "deterministic_triton"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True)
    dump(args.out_dir / "protocol.json", {
        "families": FAMILIES, "trials": TRIALS, "orders": ORDERS,
        "modes": {mode: {"flags": MODES[mode], "dtype": dtype_for(mode)} for mode in args.mode},
        "stagger": 64, "ready_timeout_s": args.ready_timeout,
        "parity_gate": "exact token digest for every role in all four replays",
        "scope": "replay of previously used inputs; not independent validation",
    })
    failed = []
    for mode in args.mode:
        print(f"{mode}: same-policy repeats and cross-priority token parity", flush=True)
        out = args.out_dir / mode
        try:
            result = summarize(run(args, out, priority_collect=collect, extra_args=MODES[mode],
                                   dtype=dtype_for(mode)))
        except (OSError, RuntimeError, ValueError) as exc:
            dump(out / "failure.json", {"error": str(exc), "mode": mode})
            failed.append(mode)
            continue
        dump(out / "summary.json", result)
        print(json.dumps(result), flush=True)
    if failed:
        raise SystemExit("Incomplete execution modes: " + ", ".join(failed))


if __name__ == "__main__":
    main()
