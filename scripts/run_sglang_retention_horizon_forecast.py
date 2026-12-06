#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Audit four-window KV retention under correct, wrong, and missing forecasts."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean
from time import monotonic_ns
from urllib.request import urlopen

import run_sglang_retention_horizon as horizon
from run_sglang_retention_externality import (
    FLOOR_MS,
    JITTER_MS,
    MIN_READBACK_BYTES,
    MS,
    ORDERS,
    PROCESSES,
    RESUME_SLO_MS,
    SLOTS,
    TAIL_MARGIN_MS,
    allocation,
    cache_hit,
    dump,
    elapsed,
    launch,
    profile_coverage,
    run,
    select,
)

LENGTHS = (1968, 2000)
CYCLES, BLOCKS, TICK_MS = 4, 2, 165
PRESSURE_LENGTHS = tuple((1280 - 64 * c, 1248 - 64 * c) for c in range(CYCLES))
OUTCOMES = ("victim_idle", "victim_returns")
FORECASTS = ("no_earlier_return", "earlier_return", "unknown")
POLICIES = ("never", "always", "conditional")
CASES = tuple(product(OUTCOMES, FORECASTS))
PHASES = ("pressure_a", "pressure_b", "peer", "target")
ROOT_BASE = 65000


def action(policy, forecast):
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}")
    return "gpu" if policy == "always" or (
        policy == "conditional" and forecast == "no_earlier_return"
    ) else "host"


def schedule(length, root, outcome):
    """The returning victim is pressure-A; idle traces reuse pressure-B."""
    yield "prime", root, length
    for cycle, (a_length, b_length) in enumerate(PRESSURE_LENGTHS):
        a_token, b_token = root + 1 + 2 * cycle, root + 2 + 2 * cycle
        yield f"{cycle}/pressure_a", a_token, a_length
        yield f"{cycle}/pressure_b", b_token, b_length
        yield f"{cycle}/peer", a_token if outcome == "victim_returns" else b_token, (
            a_length if outcome == "victim_returns" else b_length
        )
        yield f"{cycle}/target", root, length


def replay(port, length, outcome, arm, root, selector):
    with urlopen(f"http://127.0.0.1:{port}/flush_cache", timeout=10) as response:
        response.read()
    fee = select(selector, root if arm == "gpu" else -1)
    anchor = monotonic_ns()
    steps = {}
    for i, (phase, token, n) in enumerate(schedule(length, root, outcome)):
        due = anchor + i * TICK_MS * MS
        steps[phase] = horizon.request_at(
            port, token, n, due
        ) | {"due_ns": due, "token": token, "length": n}
    return dict(arm=arm, outcome=outcome, steps=steps, fee_ms=fee if arm == "gpu" else 0)


def collect(port, out, process, selector, *, profile=False):
    rows, windows = {}, {}
    lengths = LENGTHS[::-1] if process % 2 else LENGTHS
    for length in lengths:
        for outcome in OUTCOMES:
            if profile:
                policies = ("never", "always")
                for policy in policies:
                    arm = action(policy, "unknown")
                    root = ROOT_BASE + 200 * process + 64 * LENGTHS.index(length) + 32 * OUTCOMES.index(outcome)
                    key = f"{length}/{outcome}/profile/{policy}"
                    row = replay(port, length, outcome, arm, root, selector)
                    rows[key] = row | {"policy": policy, "decision_ms": 0}
                    windows.update({
                        f"{key}/{phase}": request
                        for phase, request in row["steps"].items()
                        if phase != "prime"
                    })
                    dump(out / "workflows.json", rows)
                continue

            for forecast in FORECASTS:
                for block in range(BLOCKS):
                    case_index = CASES.index((outcome, forecast))
                    order = list(POLICIES)
                    offset = (process + block + case_index) % len(order)
                    order = order[offset:] + order[:offset]
                    if block % 2:
                        order.reverse()
                    root = (
                        ROOT_BASE
                        + 200 * process
                        + 64 * LENGTHS.index(length)
                        + 32 * OUTCOMES.index(outcome)
                        + 8 * block
                    )
                    for policy in order:
                        start = monotonic_ns()
                        arm = action(policy, forecast)
                        decision_ms = (monotonic_ns() - start) / MS
                        row = replay(port, length, outcome, arm, root, selector)
                        key = f"{length}/{outcome}/{forecast}/{block}/{policy}"
                        rows[key] = row | {"policy": policy, "decision_ms": decision_ms}
                        dump(out / "workflows.json", rows)
    if profile:
        dump(out / "requests.json", windows)
    return (rows, windows) if profile else rows


def mechanism_witness(rows, copies, coverage):
    expected = {}
    for key, row in rows.items():
        length, outcome, *_ = key.split("/")
        for phase, request in row["steps"].items():
            if phase == "prime":
                continue
            cycle, role = phase.split("/")
            should_read = (
                (role == "target" and row["arm"] == "host")
                or (
                    role == "peer"
                    and outcome == "victim_returns"
                    and row["arm"] == "gpu"
                )
                or (
                    role == "target"
                    and outcome == "victim_returns"
                    and row["arm"] == "gpu"
                    and cycle == "0"
                )
            )
            expected[f"{key}/{phase}"] = (
                should_read,
                request,
                int(length),
                role,
                cycle,
            )
    return (
        bool(expected)
        and expected.keys() == copies.keys() == coverage.keys()
        and all(
            coverage[key] > 0
            and (
                role not in ("peer", "target")
                or cache_hit(request, request["length"])
            )
            and (copies[key]["bytes"] >= MIN_READBACK_BYTES) == should_read
            for key, (should_read, request, length, role, _cycle) in expected.items()
        )
    )


def raw_cost(row):
    return sum(elapsed(row, f"{cycle}/{phase}") for cycle in range(CYCLES) for phase in PHASES)


def audit_case(rows, outcome, forecast, order):
    if tuple(row["policy"] for row in rows) != order:
        raise ValueError("unexpected policy replay order")
    policy_rows = {row["policy"]: row for row in rows}
    if set(policy_rows) != set(POLICIES):
        raise ValueError("incomplete policy case")
    signatures = {
        policy: tuple(
            (r["token"], r["length"], r["output_digest"])
            for r in row["steps"].values()
        )
        for policy, row in policy_rows.items()
    }
    names = tuple(phase for phase, _, _ in schedule(1, 0, outcome))
    valid = len(set(signatures.values())) == 1
    valid &= all(
        row["outcome"] == outcome
        and row["arm"] == action(policy, forecast)
        and tuple(row["steps"]) == names
        and all(
            abs(step["submitted_ns"] - step["due_ns"]) <= JITTER_MS * MS
            for step in row["steps"].values()
        )
        and all(
            row["steps"][a]["completed_ns"] <= row["steps"][b]["due_ns"]
            for a, b in zip(names, names[1:])
        )
        and all(
            0 <= elapsed(row, f"{cycle}/{phase}", "first_ns") <= RESUME_SLO_MS
            for cycle in range(CYCLES)
            for phase in PHASES
        )
        and all(
            cache_hit(row["steps"][f"{cycle}/{phase}"], row["steps"][f"{cycle}/{phase}"]["length"])
            for cycle in range(CYCLES)
            for phase in ("peer", "target")
        )
        for policy, row in policy_rows.items()
    )
    billed = {
        policy: raw_cost(row)
        + row["fee_ms"]
        + (row["decision_ms"] if policy == "conditional" else 0)
        for policy, row in policy_rows.items()
    }
    max_ttft_ms = {
        policy: {
            phase: max(
                elapsed(row, f"{cycle}/{phase}", "first_ns")
                for cycle in range(CYCLES)
            )
            for phase in PHASES
        }
        for policy, row in policy_rows.items()
    }
    tail_delta_ms = {
        policy: {
            phase: max_ttft_ms[policy][phase] - max_ttft_ms["never"][phase]
            for phase in ("pressure_a", "pressure_b", "peer")
        }
        for policy in ("always", "conditional")
    }
    selected = action("conditional", forecast)
    same_action_policy = "always" if selected == "gpu" else "never"
    return dict(
        valid=bool(valid),
        outcome=outcome,
        forecast=forecast,
        conditional_arm=selected,
        conditional_retains=selected == "gpu",
        conditional_cascade=outcome == "victim_returns" and selected == "gpu",
        versus_never_ms=billed["never"] - billed["conditional"],
        versus_always_ms=billed["always"] - billed["conditional"],
        same_action_noise_ms=abs(raw_cost(policy_rows["conditional"]) - raw_cost(policy_rows[same_action_policy])),
        raw_ms={policy: raw_cost(row) for policy, row in policy_rows.items()},
        billed_ms=billed,
        max_ttft_ms=max_ttft_ms,
        tail_delta_ms=tail_delta_ms,
        tail_margin_ok=all(
            delta <= TAIL_MARGIN_MS
            for phase_deltas in tail_delta_ms.values()
            for delta in phase_deltas.values()
        ),
    )


def assess(stages):
    if len(stages) != PROCESSES:
        raise ValueError("incomplete process set")
    output = {}
    for length in LENGTHS:
        processes = []
        for process, rows in enumerate(stages):
            cases = {}
            for outcome, forecast in CASES:
                blocks = []
                for block in range(BLOCKS):
                    order = list(POLICIES)
                    offset = (process + block + CASES.index((outcome, forecast))) % len(order)
                    order = order[offset:] + order[:offset]
                    if block % 2:
                        order.reverse()
                    group = [
                        rows[f"{length}/{outcome}/{forecast}/{block}/{policy}"]
                        for policy in order
                    ]
                    blocks.append(audit_case(group, outcome, forecast, tuple(order)))
                cases[f"{outcome}/{forecast}"] = blocks
            all_cases = [cell for pair in cases.values() for cell in pair]
            noise = mean(cell["same_action_noise_ms"] for cell in all_cases)
            processes.append(
                dict(
                    valid=all(cell["valid"] for cell in all_cases),
                    cases=cases,
                    noise_ms=noise,
                    conditional_retains=sum(cell["conditional_retains"] for cell in all_cases),
                    cascades=sum(cell["conditional_cascade"] for cell in all_cases),
                    versus_never_ms=mean(cell["versus_never_ms"] for cell in all_cases),
                    versus_always_ms=mean(cell["versus_always_ms"] for cell in all_cases),
                    correct_safe_ms=mean(
                        cell["versus_never_ms"]
                        for cell in cases["victim_idle/no_earlier_return"]
                    ),
                    false_safe_ms=mean(
                        cell["versus_never_ms"]
                        for cell in cases["victim_returns/no_earlier_return"]
                    ),
                    tail_margin_ok=all(cell["tail_margin_ok"] for cell in all_cases),
                    max_ttft_ms={
                        policy: {
                            phase: max(
                                cell["max_ttft_ms"][policy][phase] for cell in all_cases
                            )
                            for phase in PHASES
                        }
                        for policy in POLICIES
                    },
                )
            )
        floor = max(FLOOR_MS, *(cell["noise_ms"] for cell in processes))
        output[str(length)] = dict(
            processes=processes,
            floor_ms=floor,
            # This is an evaluation, not an assumed pass: wrong forecasts can
            # produce the measured cascade the experiment was designed to expose.
            scored_valid=all(cell["valid"] for cell in processes),
            passed=all(
                cell["valid"]
                and cell["correct_safe_ms"] > floor
                and cell["versus_never_ms"] > floor
                and cell["versus_always_ms"] > 0
                and cell["tail_margin_ok"]
                and all(
                    max(cell["max_ttft_ms"][policy].values()) <= RESUME_SLO_MS
                    for policy in POLICIES
                )
                for cell in processes
            ),
        )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18912)
    args = parser.parse_args()
    args.model = args.model.resolve(strict=True)
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True)
    args.ready_timeout, args.profile_seconds = 30, 45
    dump(
        args.out_dir / "protocol.json",
        dict(
            model=str(args.model),
            lengths=LENGTHS,
            slots=SLOTS,
            cycles=CYCLES,
            tick_ms=TICK_MS,
            pressure_lengths=PRESSURE_LENGTHS,
            outcomes=OUTCOMES,
            forecasts=FORECASTS,
            policies=POLICIES,
            processes=PROCESSES,
            blocks=BLOCKS,
            orders=ORDERS,
            floor_ms=FLOOR_MS,
            target_ttft_slo_ms=RESUME_SLO_MS,
            background_tail_margin_ms=TAIL_MARGIN_MS,
            readback_bytes_min=MIN_READBACK_BYTES,
            action_rule="retain target iff policy=always or policy=conditional and forecast=no_earlier_return",
            outcome_rule="victim_returns reuses each cycle's pressure_a before target resume; "
                         "victim_idle reuses pressure_b",
            profiled_signature="idle: host target reads each cycle, retained target reads none; "
                               "returning victim: host target reads each cycle, retained target "
                               "reads peer each cycle and target on cycle zero only",
            net="sum of four-cycle response times for pressure_a, pressure_b, peer, target; "
                "plus selector update and conditional decision cost",
            failure_policy="record all forecast cells; do not drop SLO failures or cascade outcomes",
            pass_rule="valid paired replay, conditional safe-state and balanced-grid gains exceed "
                      "measured same-action floor, conditional beats always, all policies satisfy absolute TTFT SLO",
        ),
    )
    selector = args.out_dir / "selector"
    select(selector, -1)

    def stage(name, process, profile=False):
        path = args.out_dir / name
        return run(
            args,
            path,
            SLOTS,
            dtype="bfloat16",
            launch=launch(selector),
            profile_kv=profile,
            extra_args=("--attention-backend", "flashinfer"),
            kv_collect=lambda port, dst: collect(port, dst, process, selector, profile=profile),
        )

    print("Independently profile idle/returning-victim readbacks before scoring", flush=True)
    (profile_rows, windows), copies = stage("profile", PROCESSES, True)
    coverage = profile_coverage(args.out_dir / "profile/cuda.sqlite", windows)
    verified = mechanism_witness(profile_rows, copies, coverage)
    dump(
        args.out_dir / "mechanism.json",
        dict(verified=verified, copies=copies, coverage=coverage, windows=len(windows)),
    )
    if not verified:
        print("Forecast mechanism witness failed; no scoring", flush=True)
        return

    stages, pools = [], []
    for process in range(PROCESSES):
        print(f"Unprofiled forecast grid: process {process + 1}/{PROCESSES}", flush=True)
        rows, _ = stage(f"plain-{process}", process, False)
        stages.append(rows)
        pools.append(allocation(args.out_dir / f"plain-{process}/server.log"))
    dump(args.out_dir / "summary.json", dict(families=assess(stages), gpu_pools=pools))


if __name__ == "__main__":
    main()
