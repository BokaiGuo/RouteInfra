#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prospective retention-policy stress test with exogenous forecast errors."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean
from time import monotonic_ns

from run_sglang_retention_externality import (
    BLOCKS, FLOOR_MS, JITTER_MS, MS, PHASES, PROCESSES, RESUME_SLO_MS, SLOTS,
    TAIL_MARGIN_MS, allocation, cache_hit, dump, elapsed, launch, profile_audit,
    profile_coverage, replay, run, select, step_length, total,
)

LENGTHS = (1584, 1904)
FORECASTS = ("no_earlier_return", "earlier_return", "unknown")
OUTCOMES = ("victim_idle", "victim_returns")
POLICIES = ("never", "always", "conditional")
CASES = tuple(product(OUTCOMES, FORECASTS))


def action(policy, forecast):
    if policy not in POLICIES:
        raise ValueError("unknown policy")
    return "gpu" if policy == "always" or (
        policy == "conditional" and forecast == FORECASTS[0]) else "host"


def collect(port, out, process, selector, *, profile=False):
    rows, windows = {}, {}
    for length in LENGTHS[:: -1 if process % 2 else 1]:
        for block in range(1 if profile else BLOCKS):
            cases = [(outcome, "unknown") for outcome in OUTCOMES] if profile else CASES
            for case, (outcome, forecast) in enumerate(cases[:: -1 if (block + process) % 2 else 1]):
                root = 57500 + 200 * process + 64 * LENGTHS.index(length) + 28 * block + 4 * case
                if profile:
                    policies = POLICIES[:2]
                else:
                    offset = (process + block + case) % len(POLICIES)
                    policies = POLICIES[offset:] + POLICIES[:offset]
                    if block % 2:
                        policies = policies[::-1]
                for policy in policies:
                    start = monotonic_ns()
                    arm = action(policy, forecast)
                    decision_ms = (monotonic_ns() - start) / MS
                    key = f"{length}/{outcome}/{forecast}/{block}/{policy}"
                    # Compute the action before the replay harness sees the outcome.
                    row = replay(port, length, outcome, arm, root, selector)
                    rows[key] = row | {"decision_ms": decision_ms}
                    windows.update({f"{key}/{p}": row["steps"][p] for p in PHASES[2:]})
                    dump(out / "workflows.json", rows)
    if profile:
        dump(out / "requests.json", windows)
    return (rows, windows) if profile else rows


def audit(rows, length, outcome, forecast):
    if any(rows[p]["arm"] != action(p, forecast) for p in POLICIES):
        raise ValueError("policy replay disagrees with its frozen action")
    signatures = set()
    valid = True
    for row in rows.values():
        steps = row["steps"]
        signatures.add(tuple((r["token"], r["length"], r["output_digest"]) for r in steps.values()))
        valid &= (tuple(steps) == PHASES
            and all(abs(r["submitted_ns"] - r["due_ns"]) <= JITTER_MS * MS for r in steps.values())
            and all(steps[a]["completed_ns"] <= steps[b]["due_ns"] for a, b in zip(PHASES, PHASES[1:]))
            and all(0 <= elapsed(row, p, "first_ns") <= RESUME_SLO_MS for p in PHASES[2:])
            and all(cache_hit(steps[p], step_length(length, outcome, p)) for p in ("peer", "target")))
    latencies = {p: total(r) for p, r in rows.items()}
    # Selector writes for the never arm and abstentions are harness resets, not deployed actions.
    fees = {p: (r["update_ms"] if r["arm"] == "gpu" else 0)
            + (r["decision_ms"] if p == "conditional" else 0) for p, r in rows.items()}
    billed = {p: latencies[p] + fees[p] for p in POLICIES}
    return dict(valid=valid and len(signatures) == 1,
        same_action_noise_ms=abs(latencies["conditional"] -
            latencies["always" if action("conditional", forecast) == "gpu" else "never"]),
        conditional_retains=action("conditional", forecast) == "gpu",
        conditional_cascade=outcome == "victim_returns" and action("conditional", forecast) == "gpu",
        versus_never_ms=billed["never"] - billed["conditional"],
        versus_always_ms=billed["always"] - billed["conditional"],
        raw_always_gain_ms=latencies["never"] - latencies["always"],
        costs_ms=fees, background_ttft_ms={p: {k: elapsed(r, k, "first_ns")
            for k in ("pressure", "peer")} for p, r in rows.items()})


def assess(stages):
    if len(stages) != PROCESSES:
        raise ValueError("incomplete processes")
    output = {}
    for length in LENGTHS:
        cells = []
        for rows in stages:
            cases = {f"{outcome}/{forecast}": [
                audit({p: rows[f"{length}/{outcome}/{forecast}/{b}/{p}"] for p in POLICIES},
                      length, outcome, forecast) for b in range(BLOCKS)] for outcome, forecast in CASES}
            items = [r for group in cases.values() for r in group]
            tails = {p: {phase: max(r["background_ttft_ms"][p][phase] for r in items)
                         for phase in ("pressure", "peer")} for p in POLICIES}
            cells.append(dict(cases=cases, valid=all(r["valid"] for r in items),
                noise_ms=mean(r["same_action_noise_ms"] for r in items),
                correct_safe_ms=mean(r["versus_never_ms"] for r in cases[f"victim_idle/{FORECASTS[0]}"]),
                cascades=sum(r["conditional_cascade"] for r in items), tail_ttft_ms=tails,
                **{k: mean(r[k] for r in items) for k in ("versus_never_ms", "versus_always_ms")}))
        floor = max(FLOOR_MS, *(p["noise_ms"] for p in cells))
        output[length] = dict(processes=cells, floor_ms=floor,
            passed=all(p["valid"] and p["cascades"] == 0
                and min(p["correct_safe_ms"], p["versus_never_ms"]) > floor
                and p["versus_always_ms"] > 0
                and all(p["tail_ttft_ms"]["conditional"][k] - p["tail_ttft_ms"]["never"][k]
                        <= TAIL_MARGIN_MS for k in ("pressure", "peer")) for p in cells))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18910)
    args = parser.parse_args()
    args.model = args.model.resolve(strict=True)
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True)
    args.ready_timeout, args.profile_seconds = 28, 40
    dump(args.out_dir / "protocol.json", dict(model=str(args.model), lengths=LENGTHS, slots=SLOTS,
        cases=CASES, policies=POLICIES, processes=PROCESSES, blocks=BLOCKS,
        forecasting="exogenous, balanced stress grid; not an estimate of forecast prevalence",
        estimated_cascade="profile-established action by outcome; no profiler in scoring processes",
        floor_ms=FLOOR_MS, tail_margin_ms=TAIL_MARGIN_MS, slo_ms=RESUME_SLO_MS, jitter_ms=JITTER_MS,
        pass_rule="valid, no cascades, safe and overall gain vs never > process noise/practical floor, "
                  "gain vs always > 0, background sample maxima within margin in all processes"))
    selector = args.out_dir / "selector"
    select(selector, -1)
    path = args.out_dir / "profile"
    print("Trace readback mechanisms independently of the forecast stress grid", flush=True)
    (rows, windows), copies = run(args, path, SLOTS, dtype="bfloat16", launch=launch(selector),
        extra_args=("--attention-backend", "flashinfer"),
        kv_collect=lambda port, dst: collect(port, dst, PROCESSES, selector, profile=True))
    coverage = profile_coverage(path / "cuda.sqlite", windows)
    verified = profile_audit(rows, copies, coverage)
    dump(args.out_dir / "mechanism.json", dict(verified=verified, copies=copies, coverage=coverage))
    if not verified:
        print("Profiling failed the frozen signature; no scoring", flush=True)
        return
    stages, pools = [], []
    for process in range(PROCESSES):
        print(f"Unprofiled policy replay {process + 1}/{PROCESSES}", flush=True)
        path = args.out_dir / f"plain-{process}"
        select(selector, -1)
        rows, _ = run(args, path, SLOTS, dtype="bfloat16", launch=launch(selector), profile_kv=False,
            extra_args=("--attention-backend", "flashinfer"),
            kv_collect=lambda port, dst: collect(port, dst, process, selector))
        stages.append(rows)
        pools.append(allocation(path / "server.log"))
    dump(args.out_dir / "summary.json", dict(families=assess(stages), gpu_pools=pools))


if __name__ == "__main__":
    main()
