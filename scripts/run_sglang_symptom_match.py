#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Calibrate a common resume-TTFT interval without conflating queue and KV."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
from statistics import median
from threading import Event
import time

from probe_sglang_host_kv import audit_nsys
from run_sglang_priority_kv_mechanisms import dump, generate, profile_coverage, run

COUNTS = (23, 26, 29)
LENGTHS = (1536, 1760)
WAIT = .160
MATCH_MS = 6
FLAGS = ("--attention-backend", "flashinfer", "--enable-request-time-stats-logging")
QUEUE = re.compile(r"Req Time Stats\(rid=([^,]+),.*?\): queue_duration=([\d.]+)\s*(ms|us|s)")


def queue_times(log):
    result = {}
    for rid, value, unit in QUEUE.findall(log):
        if rid in result:
            raise ValueError(f"duplicate scheduler measurement: {rid}")
        result[rid] = float(value) * {"s": 1000, "ms": 1, "us": .001}[unit]
    return result


def at(port, token, length, due, rid, priority=None):
    time.sleep(max(0, (due - time.monotonic_ns()) / 1e9))
    row = generate(port, token, length, priority=priority, rid=rid)
    return row | {"release_ms": (row["first_ns"] - due) / 1e6,
                  "lag_ms": (row["submitted_ns"] - due) / 1e6}


def collect_a(port, out):
    rows = {}
    for trial in range(3):
        for count in COUNTS:
            for p in ((0, 10) if trial % 2 == 0 else (10, 0)):
                rid = f"a-{count}-{trial}-{p}"
                token = 33500 + count * 64 + trial * 8
                with ThreadPoolExecutor(3) as pool:
                    active = [Event(), Event()]
                    decoders = [pool.submit(generate, port, token+k, 192, n, 0, active[k])
                                for k, n in enumerate((count, 54))]
                    if not all(e.wait(10) for e in active):
                        raise RuntimeError("decode did not start")
                    due = time.monotonic_ns() + round(WAIT * 1e9)
                    time.sleep(.130)
                    competitor = pool.submit(generate, port, token+2, 192, 4, 0)
                    row = at(port, token+3, 128, due, rid, p)
                    c = competitor.result()
                    trailing = [f.result() for f in decoders]
                    rows[rid] = row | {"count": count, "trial": trial, "priority": p,
                                        "competitor_first": c["first_ns"] < row["first_ns"],
                                        "both_active": all(d["first_ns"] < row["submitted_ns"] < d["last_ns"]
                                                           for d in trailing),
                                        "competitor_submitted_first": c["submitted_ns"] < row["submitted_ns"]}
                dump(out / "requests.json", rows)
    return rows


def collect_b(port, out):
    rows = {}
    for trial in range(3):
        for length in LENGTHS:
            prefix = f"b-{length}-{trial}"
            token = 37000 + trial*32 + LENGTHS.index(length)*8
            cold = generate(port, token, length)
            generate(port, token, length)
            for offset in (1, 2):
                generate(port, token+offset, length)
            due = time.monotonic_ns() + round(WAIT * 1e9)
            resumed = at(port, token, length, due, prefix)
            hot = generate(port, token, length, rid=prefix+"-hot")
            if not cold["output_digest"] == resumed["output_digest"] == hot["output_digest"]:
                raise ValueError("cold/resume/hot token parity failed")
            rows[prefix] = resumed | {"length": length, "trial": trial}
            rows[prefix+"-hot"] = hot
            dump(out / "requests.json", rows)
    return rows


def attach(out, rows):
    copies = audit_nsys(out / "cuda.sqlite", out / "requests.json")
    coverage = profile_coverage(out / "cuda.sqlite", rows)
    queue = queue_times((out / "server.log").read_text())
    if not rows.keys() <= queue.keys():
        raise ValueError(f"missing request-level queue data: {rows.keys() - queue.keys()}")
    return {key: row | {"queue_ms": queue[key], "h2d_bytes": copies[key]["bytes"],
                        "h2d_copy_ms_sum": copies[key]["sum_copy_ms"],
                        "kernels": coverage[key]} for key, row in rows.items()}


def assess(a, small, large):
    aa, bb = {}, {}
    for count in COUNTS:
        pairs = [(a[f"a-{count}-{t}-0"], a[f"a-{count}-{t}-10"]) for t in range(3)]
        good = [x["both_active"] and y["both_active"]
                and x["competitor_submitted_first"] and y["competitor_submitted_first"]
                and x["competitor_first"] and not y["competitor_first"]
                and x["queue_ms"] >= 5 and x["queue_ms"] - y["queue_ms"] >= 3
                and x["output_digest"] == y["output_digest"]
                and max(x["lag_ms"], y["lag_ms"]) <= 5
                and x["h2d_bytes"] == y["h2d_bytes"] == 0 for x, y in pairs]
        aa[count] = {"eligible_pairs": sum(good), "ttft": [x["release_ms"] for x, _ in pairs],
                     "queue": [x["queue_ms"] for x, _ in pairs],
                     "paired_benefit": [x["release_ms"]-y["release_ms"] for x, y in pairs]}
    for length in LENGTHS:
        keys = [f"b-{length}-{t}" for t in range(3)]
        good = [small[k]["h2d_bytes"] > 0 and large[k]["h2d_bytes"] == 0
                and small[k+"-hot"]["h2d_bytes"] == large[k+"-hot"]["h2d_bytes"] == 0
                and small[k]["queue_ms"] < 5 and large[k]["queue_ms"] < 5
                and small[k]["output_digest"] == large[k]["output_digest"]
                and max(small[k]["lag_ms"], large[k]["lag_ms"]) <= 5 for k in keys]
        bb[length] = {"eligible_pairs": sum(good), "ttft": [small[k]["release_ms"] for k in keys],
                      "queue": [small[k]["queue_ms"] for k in keys],
                      "bytes": [small[k]["h2d_bytes"] for k in keys],
                      "paired_benefit": [small[k]["release_ms"]-large[k]["release_ms"] for k in keys]}
    matches = []
    for count, x in aa.items():
        for length, y in bb.items():
            gaps = [abs(v-w) for v, w in zip(sorted(x["ttft"]), sorted(y["ttft"]), strict=True)]
            if x["eligible_pairs"] == y["eligible_pairs"] == 3 and max(gaps) <= MATCH_MS:
                matches.append({"a_count": count, "b_length": length, "sorted_gaps_ms": gaps})
    return {"A": aa, "B": bb, "calibration_matches": matches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18797)
    parser.add_argument("--ready-timeout", type=float, default=32)
    parser.add_argument("--profile-seconds", type=int, default=40)
    args = parser.parse_args()
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True)
    dump(args.out_dir / "protocol.json", {"wait_s": WAIT, "counts": COUNTS, "lengths": LENGTHS,
         "repeats": 3, "match_max_sorted_sample_gap_ms": MATCH_MS, "dtype": "bfloat16",
         "phase": "calibration only", "profile_seconds": args.profile_seconds,
         "require_all_three_mechanism_gates": True})
    outputs = {}
    for name, slots in (("A", None), ("B-small", 4096), ("B-large", 8192)):
        out = args.out_dir / name
        print(f"{name}: measuring real scheduler queue, CUDA copies and release-to-first-token", flush=True)
        data = run(args, out, slots, dtype="bfloat16", extra_args=FLAGS,
                   priority_collect=collect_a, profile_priority=slots is None, kv_collect=collect_b)
        outputs[name] = attach(out, data if slots is None else data[0])
        dump(out / "integrated.json", outputs[name])
    dump(args.out_dir / "summary.json", assess(outputs["A"], outputs["B-small"], outputs["B-large"]))


if __name__ == "__main__":
    main()
