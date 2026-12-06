#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Measure bounded continuation admission reservation on whole workflows."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from threading import Event
import time

from run_sglang_priority_kv_mechanisms import dump, generate, run
from run_sglang_priority_parity import MODES
from run_sglang_resume_admission_boundary import sleep_until

FAMILIES = ((320, 160, 272, 64, 11), (640, 192, 400, 80, 17))
# All requests are kept in denominators. Use the same bounds for both arms.
REPEATS = 4
TOOL_S = .130
ARRIVAL_S = .060
RELEASE_CAP_S = .150
SLO = {"workflow_ms": 1800, "background_ttft_ms": 450, "background_total_ms": 2200,
       "long_total_ms": 4200, "long_gap_ms": 120}
PENALTY_MS = {"background_ttft_ms": 220, "background_total_ms": 250,
              "long_total_ms": 150, "long_gap_ms": 60}
MIN_GAIN_MS = 8
ORDER = ("keep", "reserve", "repeat_keep")


def replay(port, root, family, arm):
    length, long_n, resume_n, background_n, output_n = family
    with ThreadPoolExecutor(3) as pool:
        active = Event()
        long = pool.submit(generate, port, root, length, long_n, 0, active)
        if not active.wait(10):
            raise RuntimeError("long decode missing")
        first = generate(port, root + 1, 128, 1, 0)
        anchor = first["completed_ns"]
        resume_started = Event()

        def background():
            sleep_until(anchor, ARRIVAL_S)
            if arm == "reserve":
                resume_started.wait(max(0.0, RELEASE_CAP_S - (time.monotonic_ns()-anchor) / 1e9))
            return generate(port, root + 2, length, background_n, 0)

        job = pool.submit(background)
        sleep_until(anchor, TOOL_S)
        resume = generate(port, root + 3, resume_n, output_n, 0, resume_started)
        final = generate(port, root + 4, resume_n + 16, 1, 0)
        return {"first": first, "resume": resume, "final": final, "long": long.result(),
                "background": job.result()}


def measure(rows, arm):
    first, resume, final, long, bg = (rows[k] for k in ("first", "resume", "final", "long", "background"))
    anchor = first["completed_ns"]
    planned = anchor + round(ARRIVAL_S * 1e9)
    due = anchor + round(TOOL_S * 1e9)
    ms = lambda ns: ns / 1e6
    visible = {
        "workflow_ms": ms(final["completed_ns"] - first["submitted_ns"]),
        "background_ttft_ms": ms(bg["first_ns"] - planned),
        "background_total_ms": ms(bg["completed_ns"] - planned),
        "long_total_ms": ms(long["completed_ns"] - long["submitted_ns"]),
        "long_gap_ms": long["max_stream_gap_ms"],
    }
    claimed = bg["first_ns"] < resume["submitted_ns"] < bg["last_ns"]
    reserved = resume["first_ns"] < bg["first_ns"] and resume["submitted_ns"] <= bg["submitted_ns"]
    arrival_lag = ms(bg["submitted_ns"] - planned)
    # Client observations attest the intended contention/order, not engine admission timestamps.
    return visible | {"resume_release_ms": ms(resume["first_ns"] - due),
                      "background_submit_lag_ms": arrival_lag,
                      "shape_valid": (0 <= ms(resume["submitted_ns"] - due) <= 10
                                      and long["first_ns"] < resume["submitted_ns"] < long["last_ns"]
                                      and (reserved and 0 <= arrival_lag <= 100 if arm == "reserve"
                                           else claimed and 0 <= arrival_lag <= 10)),
                      "slo": all(visible[k] <= limit for k, limit in SLO.items())}


def assess(pairs):
    result = {}
    for family in range(len(FAMILIES)):
        trials = [p for p in pairs if p["family"] == family]
        if len(trials) != REPEATS:
            result[str(family)] = {"passed": False, "missing_trials": REPEATS-len(trials)}
            continue
        values = [p["metrics"] for p in trials]
        gain = [v["keep"]["workflow_ms"] - v["reserve"]["workflow_ms"] for v in values]
        null = [v["keep"]["workflow_ms"] - v["repeat_keep"]["workflow_ms"] for v in values]
        regressions = {key: max(v["reserve"][key] - v["keep"][key] for v in values)
                       for key in PENALTY_MS}
        floor = max(MIN_GAIN_MS, *(abs(x) for x in null))
        checks = {
            "shape": all(arm["shape_valid"] for row in values for arm in row.values()),
            "parity": all(not p["mismatch"] for p in trials),
            "slo": all(arm["slo"] for row in values for arm in row.values()),
            "background_noninferiority": all(regressions[k] <= cap for k, cap in PENALTY_MS.items()),
            "gain_above_null": min(gain) > floor,
        }
        result[str(family)] = {"passed": all(checks.values()), "checks": checks, "gain_ms": gain,
                               "median_gain_ms": median(gain), "same_policy_ms": null, "floor_ms": floor,
                               "max_background_regression_ms": regressions}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18843)
    parser.add_argument("--ready-timeout", type=float, default=60)
    args = parser.parse_args()
    args.model = args.model.resolve(strict=True)
    out = args.out_dir.resolve()
    out.mkdir(parents=True)
    dump(out / "protocol.json", {"families": FAMILIES, "repeats": REPEATS, "order": ORDER,
         "tool_s": TOOL_S, "background_arrival_s": ARRIVAL_S, "release_cap_s": RELEASE_CAP_S,
         "slo": SLO, "background_noninferiority_margins_ms": PENALTY_MS, "minimum_gain_ms": MIN_GAIN_MS,
         "estimand": "critical workflow from first submission to final completion incl. tool wait",
         "engine": "BF16 deterministic Triton; KV reuse off; no profiling"})

    def collect(port, _):
        pairs, errors = [], []
        for i, family in enumerate(FAMILIES):
            for trial in range(REPEATS):
                order = ORDER if (trial + i) % 2 == 0 else ORDER[::-1]
                root = 49600 + i*128 + trial*8
                try:
                    arms = {arm: replay(port, root, family, arm) for arm in order}
                    mismatch = sorted(role for role in arms["keep"] if
                                      len({r[role]["output_digest"] for r in arms.values()}) != 1)
                    pairs.append(dict(family=i, trial=trial, order=order, arms=arms, mismatch=mismatch,
                                      metrics={arm: measure(rows, arm) for arm, rows in arms.items()}))
                except Exception as exc:
                    errors.append(dict(family=i, trial=trial, error=f"{type(exc).__name__}: {exc}"))
                dump(out / "pairs.json", pairs)
                dump(out / "errors.json", errors)
                print(f"family {i}, trial {trial} finished", flush=True)
        return pairs

    pairs = run(args, out / "engine", dtype="bfloat16",
                extra_args=MODES["deterministic_triton_bf16"], priority_collect=collect)
    dump(out / "summary.json", assess(pairs))


if __name__ == "__main__":
    main()
