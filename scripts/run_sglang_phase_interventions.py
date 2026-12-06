#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Local SGLang priority parity and fixed-resume pressure timing controls."""

import argparse
from itertools import combinations
from pathlib import Path
from statistics import median

from run_sglang_cutover_cost import dump, generate, server
from run_sglang_event_and_dose import collect_a
from run_sglang_priority_kv_mechanisms import profile_coverage, run
from run_sglang_same_resume_match import A_FLAGS
from run_sglang_readback_dose import replay, signature

B_LENGTHS = (1552, 1792)
ROUND_COUNT = 4
DELAY_NS = 25_000_000
RESUME_NS = 450_000_000
A_LENGTHS = (1664, 1808)


def first_difference(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                min(len(a), len(b)) if len(a) != len(b) else None)


def audit_a(rows):
    groups = {}
    for key, row in rows.items():
        groups.setdefault(key.rsplit("-", 2)[0], []).append((key, row))
    pairs = []
    for group in groups.values():
        for (ka, a), (kb, b) in combinations(group, 2):
            valid = all(r.get("valid") and r["witness_to_submit_ms"] <= 5 for r in (a, b))
            pairs.append(dict(left=ka, right=kb, valid=bool(valid),
                              same_priority=ka.split("-")[-2] == kb.split("-")[-2],
                              same_winner=a["target_first"] == b["target_first"] if valid else None,
                              background_first_diff=[first_difference(x, y) for x, y in
                                                     zip(a["background_ids"], b["background_ids"], strict=True)]
                              if valid else None,
                              all_roles_match=a["signature"] == b["signature"] if valid else None))
    return pairs


def collect_b(port, out, *, block, profile=False):
    rows, windows = {}, {}
    for trial in range(1 if profile else 2):
        for length in B_LENGTHS[::(-1 if (block + trial) % 2 else 1)]:
            for delay in (0, DELAY_NS)[::(-1 if (block + trial) % 2 else 1)]:
                key = f"{length}-{trial}-{delay}"
                row = replay(port, length, 59000 + 64 * trial, ROUND_COUNT, rounds=ROUND_COUNT,
                             pressure_delay_ns=delay, fixed_resume_ns=RESUME_NS)
                rows[key] = row
                windows.update({f"{key}/{i}": r for i, r in row["resumes"].items()})
                dump(out / "workflows.json", rows)
    if profile:
        dump(out / "requests.json", windows)
    return windows if profile else rows


def landmarks(row):
    phases = []
    for i in range(ROUND_COUNT):
        prime = row["phases"][f"{i}/0"]
        resume = row["resumes"][str(i)]
        due = prime["completed_ns"] + RESUME_NS
        r = {"pressure": row["phases"][f"{i}/1"],
             "pressure2": row["phases"][f"{i}/2"], "resume": resume}
        m = {}
        for role, request in r.items():
            anchor = due if role == "resume" else prime["completed_ns"]
            for name, field in zip(("submit", "first", "complete"),
                                   ("submitted_ns", "first_ns", "completed_ns")):
                m[f"{role}_{name}_ms"] = (request[field] - anchor) / 1e6
            m[f"{role}_ttft_ms"] = (request["first_ns"] - request["submitted_ns"]) / 1e6
        phases.append(m)
    return phases


def audit_b(rows):
    result = {}
    for length in B_LENGTHS:
        pairs = []
        for trial in range(2):
            a, b = (rows[f"{length}-{trial}-{d}"] for d in (0, DELAY_NS))
            x, y = landmarks(a), landmarks(b)
            pairs.append(dict(parity=signature(a) == signature(b),
                              workflow_delta_ms=b["workflow_ms"] - a["workflow_ms"],
                              deltas_ms={k: median(q[k] - p[k] for p, q in zip(x, y, strict=True))
                                         for k in x[0]}))
        result[length] = pairs
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--port", type=int, default=18893)
    p.add_argument("--track", choices=("a", "b"), required=True)
    args = p.parse_args()
    args.model = args.model.resolve(strict=True)
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True)
    args.ready_timeout, args.profile_seconds = 40, 30
    if args.track == "a":
        dump(args.out_dir / "protocol.json", dict(lengths=A_LENGTHS, orders=["ABBA", "BAAB"],
                                                 fixed_tool=True, steps=26, raw_background_ids=True))
        rows, _ = run(args, args.out_dir / "event", 4096, dtype="bfloat16", profile_kv=False,
                      kv_collect=lambda port, out: collect_a(port, out, lengths=A_LENGTHS,
                                                             steps=26, fixed_tool=True, duplicate=True),
                      extra_args=(*A_FLAGS, "--decode-log-interval", "1"))
        dump(args.out_dir / "summary.json", audit_a(rows))
        return
    dump(args.out_dir / "protocol.json", dict(lengths=B_LENGTHS, delay_ns=DELAY_NS,
                                             resume_ns=RESUME_NS, rounds=ROUND_COUNT, slots=8192,
                                             plain_processes=2, trials_per_process=2))
    out = args.out_dir / "profile"
    windows, copies = run(args, out, 8192, dtype="bfloat16",
                          extra_args=("--attention-backend", "flashinfer"),
                          kv_collect=lambda port, dst: collect_b(port, dst, block=0, profile=True))
    coverage = profile_coverage(out / "cuda.sqlite", windows)
    verified = all(c["bytes"] == 0 for c in copies.values())
    dump(args.out_dir / "mechanism.json", dict(no_readback=verified, coverage=coverage, copies=copies))
    if not verified:
        return
    blocks = []
    for block in range(2):
        with server(args, args.out_dir / f"plain-{block}", 8192):
            generate(args.port, 16000, 128, 8)
            rows = collect_b(args.port, args.out_dir / f"plain-{block}", block=block)
        blocks.append(audit_b(rows))
    dump(args.out_dir / "summary.json", blocks)


if __name__ == "__main__":
    main()
