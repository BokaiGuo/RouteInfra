#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Audit same-config parent reconstruction before testing feedback arms."""

import argparse
from importlib.metadata import version
from pathlib import Path
from statistics import median
from subprocess import SubprocessError

from run_sglang_same_resume_match import A_FLAGS
from run_sglang_stage2_crossover import workflow
from run_sglang_symptom_match import attach, dump, run
from routeinfra.research.serving_crossover import Gate


LENGTHS = (1472, 1824)
TRIALS = 3
ORDER = ("keep-a", "kv", "keep-b")
GATE = Gate()


def audit(rows):
    results = {}
    for length in LENGTHS:
        for state in ("A", "B"):
            cases = []
            for trial in range(TRIALS):
                rid = f"{state}-{length}-{trial}"
                try:
                    a, b, k = (rows["plain", p][rid] for p in ("keep-a", "keep-b", "kv"))
                    x, y, z = (rows["profile", p][rid] for p in ("keep-a", "keep-b", "kv"))
                except KeyError:
                    cases.append({"trial": trial, "failures": ["missing_replay"]})
                    continue
                all_rows = (a, b, k, x, y, z)
                failures = []
                if len({r["cohort"] for r in all_rows}) != 1 or not all(r["correct"] for r in all_rows):
                    failures.append("token_parity")
                if any(r["lag_ms"] > GATE.submission_lag_ms for r in all_rows):
                    failures.append("submission_lag")
                keep = (a, b, x, y)
                if any(r["parent"] != a["parent"] or r["cached_tokens"] != a["cached_tokens"] for r in keep):
                    failures.append("parent_cache_signature")
                if state == "A" and (not all(r["parent"]["contender_queued_while_both_decoding"] for r in keep)
                                     or min(x["queue_ms"], y["queue_ms"]) < GATE.queue_ms):
                    failures.append("parent_queue")
                if (x["h2d_bytes"] != y["h2d_bytes"]
                        or (x["h2d_bytes"] > 0) != (state == "B")
                        or min(x["kernels"], y["kernels"], z["kernels"]) <= 0):
                    failures.append("parent_readback_or_profile_coverage")
                queue_delta = abs(x["queue_ms"] - y["queue_ms"])
                if queue_delta > GATE.queue_reduction_ms:
                    failures.append("queue_repeat_gap")
                plain_keep = (a, b)
                for label, part in (("keep", plain_keep), ("kv", (k,))):
                    if any(r["release_ms"] > GATE.resume_slo_ms or
                           r["workflow_ms"] > GATE.workflow_slo_ms for r in part):
                        failures.append(f"{label}_slo")
                resume_gap = abs(a["release_ms"] - b["release_ms"])
                workflow_gap = abs(a["workflow_ms"] - b["workflow_ms"])
                if resume_gap > GATE.symptom_ms or workflow_gap > GATE.minimum_net_ms:
                    failures.append("negative_control_resolution")
                cases.append({"trial": trial, "failures": failures, "queue_gap_ms": queue_delta,
                              "keep_resume_gap_ms": resume_gap, "keep_workflow_gap_ms": workflow_gap,
                              "h2d_bytes": [r["h2d_bytes"] for r in (x, y, z)],
                              "steady_kv_workflow_gain_ms": min(a["workflow_ms"], b["workflow_ms"]) - k["workflow_ms"]})
            complete = all("steady_kv_workflow_gain_ms" in c for c in cases)
            results[f"{state}-{length}"] = {
                "passed": all(not c["failures"] for c in cases),
                "kv_positive_after_resolution_gate": state == "B" and all(
                    not c["failures"] and c["h2d_bytes"][2] == 0
                    and c["steady_kv_workflow_gain_ms"] > GATE.minimum_net_ms for c in cases
                ),
                "median_steady_kv_gain_ms": median(c["steady_kv_workflow_gain_ms"] for c in cases)
                if complete else None,
                "trials": cases,
            }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18871)
    parser.add_argument("--ready-timeout", type=float, default=45)
    parser.add_argument("--profile-seconds", type=int, default=24)
    args = parser.parse_args()
    args.model = args.model.resolve(strict=True)
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True)
    dump(args.out_dir / "protocol.json", {
        "families": LENGTHS, "trials": TRIALS, "plain_order": ORDER,
        "profile_order": ORDER[::-1], "model": str(args.model), "runtime": version("sglang"),
        "gate": GATE.__dict__, "test": "independent fresh process; behavioral attestation, not KV snapshot",
    })
    rows, failures = {}, []
    for mode in ("plain", "profile"):
        for arm in ORDER if mode == "plain" else ORDER[::-1]:
            directory = args.out_dir / f"{mode}-{arm}"
            print(f"{mode}-{arm}: identical prefix and arrival recipe; KV capacity changed only for kv", flush=True)

            def collect(port, out):
                records = {}
                for trial in range(TRIALS):
                    for i, length in enumerate(LENGTHS):
                        for state in ("A", "B") if trial % 2 == 0 else ("B", "A"):
                            rid = f"{state}-{length}-{trial}"
                            records[rid] = workflow(port, state=state, action="keep", length=length,
                                                    root=44000 + trial * 32 + i * 8,
                                                    rid=rid, short_decode=22)
                            dump(out / "requests.json", records)
                return records

            try:
                records, _ = run(args, directory, 8192 if arm == "kv" else 4096,
                                 extra_args=A_FLAGS, dtype="bfloat16", kv_collect=collect,
                                 profile_kv=mode == "profile")
                if mode == "profile":
                    records = attach(directory, records)
                    dump(directory / "diagnostics.json", records)
                rows[mode, arm] = records
            except (OSError, RuntimeError, ValueError, KeyError, SubprocessError) as exc:
                failures.append({"mode": mode, "arm": arm, "error": str(exc)})
            dump(args.out_dir / "summary.json", {"results": audit(rows), "failures": failures,
                                                "completed_processes": len(rows),
                                                "planner_started": False,
                                                "transition_cost_measured": False})


if __name__ == "__main__":
    main()
