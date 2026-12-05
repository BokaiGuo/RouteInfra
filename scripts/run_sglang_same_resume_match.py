#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Test whether scheduling and KV readback can have the same resume symptom."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
import time
from urllib.request import urlopen

from run_sglang_symptom_match import FLAGS, MATCH_MS, WAIT, at, attach, collect_b, dump, generate, run

LENGTHS = (1536, 1760)
COUNTS = (20, 22)
TRIALS = range(3)
A_FLAGS = (*FLAGS, "--max-running-requests", "2", "--schedule-policy", "fcfs",
           "--enable-priority-scheduling", "--priority-scheduling-preemption-threshold", "100000")


def collect_a(port, out):
    rows = {}
    for t in TRIALS:
        for i, length in enumerate(LENGTHS):
            token = 37000 + t * 32 + i * 8
            for j, count in enumerate(COUNTS):
                root = 39000 + t * 32 + i * 8 + j * 4
                for p in ((0, 10) if (t + j) % 2 == 0 else (10, 0)):
                    rid = f"a-{length}-{count}-{t}-{p}"
                    with urlopen(f"http://127.0.0.1:{port}/flush_cache", timeout=10) as response:
                        response.read()
                    primed = generate(port, token, length)
                    with ThreadPoolExecutor(3) as pool:
                        started = (Event(), Event())
                        decoders = [pool.submit(generate, port, root+k, 192, n, 0, started[k])
                                    for k, n in enumerate((count, 54))]
                        if not all(e.wait(10) for e in started):
                            raise RuntimeError("decode did not start")
                        due = time.monotonic_ns() + round(WAIT * 1e9)
                        time.sleep(.145)
                        competitor = pool.submit(generate, port, root+2, 16, 1, 0)
                        row = at(port, token, length, due, rid, p)
                        c = competitor.result()
                        d = [f.result() for f in decoders]
                    rows[rid] = row | {
                        "prompt": [token, length],
                        "cohort_digests": [x["output_digest"] for x in [c, *d]],
                        "prime_digest": primed["output_digest"],
                        "competitor_first": c["first_ns"] < row["first_ns"],
                        "both_active": all(x["first_ns"] < row["submitted_ns"] < x["last_ns"] for x in d),
                        "competitor_waiting": c["submitted_ns"] < row["submitted_ns"] < c["first_ns"],
                    }
                    dump(out / "requests.json", rows)
    return rows


def collect_b_with_identity(port, out):
    rows = collect_b(port, out)
    for t in TRIALS:
        for i, length in enumerate(LENGTHS):
            rows[f"b-{length}-{t}"]["prompt"] = [37000 + t * 32 + i * 8, length]
    dump(out / "requests.json", rows)
    return rows


def assess(a, small, large):
    result = []
    for length in LENGTHS:
        for count in COUNTS:
            pairs = []
            for t in TRIALS:
                x, y = (a[f"a-{length}-{count}-{t}-{p}"] for p in (0, 10))
                key = f"b-{length}-{t}"
                u, v = small[key], large[key]
                expected = [37000 + t * 32 + LENGTHS.index(length) * 8, length]
                gates = {
                    "same_prompt": all(r["prompt"] == expected for r in (x, y, u, v)),
                    "resume_parity": len({r["output_digest"] for r in (x, y, u, v)}
                                         | {r["prime_digest"] for r in (x, y)}) == 1,
                    "cohort_parity": x["cohort_digests"] == y["cohort_digests"],
                    "on_time": max(r["lag_ms"] for r in (x, y, u, v)) <= 5,
                    "a_admission": all(r["both_active"] and r["competitor_waiting"] for r in (x, y))
                                   and x["competitor_first"] and not y["competitor_first"]
                                   and x["queue_ms"] >= 5 and x["queue_ms"] - y["queue_ms"] >= 3,
                    "a_gpu_resident": all(r["h2d_bytes"] == 0 and r["cached_tokens"] >= length - 16
                                          for r in (x, y)),
                    "b_readback": u["h2d_bytes"] > 0 and v["h2d_bytes"] == 0
                                  and small[key+"-hot"]["h2d_bytes"] == large[key+"-hot"]["h2d_bytes"] == 0
                                  and max(u["queue_ms"], v["queue_ms"]) < 5,
                }
                pairs.append({"gates": gates, "a": x["release_ms"], "b": u["release_ms"],
                              "a_queue": x["queue_ms"], "b_queue": u["queue_ms"],
                              "a_gain": x["release_ms"] - y["release_ms"],
                              "b_gain": u["release_ms"] - v["release_ms"], "b_bytes": u["h2d_bytes"]})
            gaps = [abs(x-y) for x, y in zip(sorted(p["a"] for p in pairs),
                                             sorted(p["b"] for p in pairs), strict=True)]
            result.append({"length": length, "short_decode": count, "pairs": pairs,
                           "gaps_ms": gaps, "match": max(gaps) <= MATCH_MS and
                           all(all(p["gates"].values()) for p in pairs)})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18797)
    parser.add_argument("--ready-timeout", type=float, default=32)
    parser.add_argument("--profile-seconds", type=int, default=55)
    args = parser.parse_args()
    root = args.out_dir.resolve()
    root.mkdir(parents=True)
    dump(root / "protocol.json", dict(phase="calibration", lengths=LENGTHS, counts=COUNTS,
         trials=list(TRIALS), contender=[16, 1], wait_s=WAIT, contender_lead_ms=15,
         match_ms=MATCH_MS, all_gates_per_pair=True, profile_seconds=args.profile_seconds))
    outputs = {}
    for name, slots, flags, collect in (
        ("A", 8192, A_FLAGS, collect_a),
        ("B-small", 4096, FLAGS, collect_b_with_identity),
        ("B-large", 8192, FLAGS, collect_b_with_identity),
    ):
        print(f"{name}: measuring queue, readback and tool-end-to-first-token", flush=True)
        out = root / name
        rows, _ = run(args, out, slots, dtype="bfloat16", extra_args=flags, kv_collect=collect)
        outputs[name] = attach(out, rows)
        dump(out / "integrated.json", outputs[name])
    dump(root / "summary.json", assess(outputs["A"], outputs["B-small"], outputs["B-large"]))


if __name__ == "__main__":
    main()
