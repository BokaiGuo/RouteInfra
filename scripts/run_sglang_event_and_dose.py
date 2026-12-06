#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SGLang mechanism tests: scheduler-witnessed queue and eight-resume dose."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
from statistics import median
from threading import Event
import time
from urllib.request import urlopen

from run_sglang_cutover_cost import server
from run_sglang_priority_kv_mechanisms import dump, generate, profile_coverage, run
from run_sglang_readback_dose import replay, signature
from run_sglang_same_resume_match import A_FLAGS
from run_sglang_symptom_match import queue_times

LENGTHS = (1600, 1712)
HOLDOUT_LENGTHS = (1552, 1792)
TOOL_NS = 160_000_000
ROUNDS = 8
DOSES = (0, ROUNDS)
POOLS = (4096, 8192, 8192, 4096)
TRIALS = 3
FLOOR_MS = 4.834657
DECODE = re.compile(r"Decode batch\. #running-req: (\d+), .*?#queue-req: (\d+),")


def wait_queue(log, timeout=.8, *, steps=1):
    deadline = time.monotonic() + timeout
    consecutive = 0
    while time.monotonic() < deadline:
        for line in log:
            match = DECODE.search(line)
            if not match:
                continue
            consecutive = consecutive + 1 if match.groups() == ("2", "1") else 0
            if consecutive == steps:
                return line.strip(), time.monotonic_ns()
        time.sleep(.001)
    raise TimeoutError("no decode step with two running and exactly one queued")


def collect_a(port, out, *, lengths=LENGTHS, steps=1, fixed_tool=False, duplicate=False,
              trials=range(TRIALS), long_count=52):
    rows = {}
    for length in lengths:
        for trial in trials:
            root = 57000 + 32 * trial + lengths.index(length) * 8
            order = (0, 10) if trial % 2 == 0 else (10, 0)
            for attempt, priority in enumerate(order + order[::-1] if duplicate else order):
                rid = f"a-{length}-{trial}-{priority}" + (f"-{attempt}" if duplicate else "")
                try:
                    with urlopen(f"http://127.0.0.1:{port}/flush_cache", timeout=10) as response:
                        response.read()
                    stamp = time.monotonic_ns()
                    prime = generate(port, root, length)
                    with (out / "server.log").open() as log, ThreadPoolExecutor(3) as pool:
                        log.seek(0, 2)
                        ready = (Event(), Event())
                        decoders = [pool.submit(generate, port, root+i+1, 192, n, 0, ready[i],
                                                retain_ids=duplicate)
                                    for i, n in enumerate((32, long_count))]
                        if not all(e.wait(10) for e in ready):
                            raise TimeoutError("background token missing")
                        tool_due = time.monotonic_ns() + TOOL_NS
                        contender = pool.submit(generate, port, root+3, 16, 1, 0)
                        witness, observed = wait_queue(log, steps=steps)
                        if fixed_tool:
                            time.sleep(max(0, (tool_due - time.monotonic_ns()) / 1e9))
                        target = generate(port, root, length, priority=priority, rid=rid)
                        c = contender.result()
                        d = [job.result() for job in decoders]
                    rows[rid] = dict(target=target, witness=witness,
                                     tool_to_first_ms=(target["first_ns"]-tool_due)/1e6 if fixed_tool else None,
                                     tool_to_submit_ms=(target["submitted_ns"]-tool_due)/1e6 if fixed_tool else None,
                                     witness_to_submit_ms=(target["submitted_ns"]-observed)/1e6,
                                     valid=(c["submitted_ns"] < target["submitted_ns"] < c["first_ns"]
                                            and all(x["first_ns"] < target["submitted_ns"] < x["last_ns"] for x in d)),
                                     target_first=target["first_ns"] < c["first_ns"],
                                     workflow_ms=(max(x["completed_ns"] for x in [target, c, *d])-stamp)/1e6,
                                     signature=[x["output_digest"] for x in [prime, target, c, *d]],
                                     **({"priority": priority, "background_ids": [x["output_ids"] for x in d]}
                                        if duplicate else {}))
                except (OSError, RuntimeError, ValueError) as exc:
                    rows[rid] = {"error": str(exc)}
                dump(out / "requests.json", rows)
    return rows


def collect_b(port, out, *, profile=False, period=0, trials=TRIALS, lengths=LENGTHS):
    rows, windows = {}, {}
    for trial in range(1 if profile else trials):
        for length in lengths[::(-1 if (period + trial) % 2 else 1)]:
            for dose in DOSES[::(-1 if (period + trial) % 2 else 1)]:
                rid = f"{length}-{trial}-{dose}"
                row = replay(port, length, 59000 + 64 * trial, dose, rounds=ROUNDS)
                rows[rid] = row
                windows.update({f"{rid}/{i}": r for i, r in row["resumes"].items()})
                dump(out / "workflows.json", rows)
                if profile:
                    dump(out / "requests.json", windows)
    return windows if profile else rows


def assess_b(rows):
    result = {}
    for length in LENGTHS:
        variants = [[{dose: period[f"{length}-{trial}-{dose}"] for dose in DOSES}
                     for trial in range(TRIALS)] for period in rows]
        delta = [[r[ROUNDS]["workflow_ms"] - r[0]["workflow_ms"] for r in p] for p in variants]
        contrasts = lambda a, b: [x-y for x, y in zip(delta[a], delta[b], strict=True)]
        effects = [contrasts(0, 1), contrasts(3, 2)]
        null = [contrasts(0, 3), contrasts(1, 2)]
        floor = max(FLOOR_MS, *(abs(x) for samples in null for x in samples))
        parity = all(len({signature(p[t][d]) for p in variants for d in DOSES}) == 1
                     for t in range(TRIALS))
        slo = all(row["workflow_ms"] <= 1000 * ROUNDS
                  and max(r["resume_ms"] for r in row["resumes"].values()) <= 100
                  for period in variants for trial in period for row in trial.values())
        result[length] = dict(effects_ms=effects, median_effects_ms=list(map(median, effects)),
                              null_ms=null, floor_ms=floor, parity=parity, slo=slo,
                              passed=parity and slo and min(map(median, effects)) > floor)
    return result


def assess_replication(blocks, *, trials=4, lengths=LENGTHS):
    """Each block contributes one median per process order and capacity."""
    if len(blocks) < 2 or any(len(block) != len(POOLS) for block in blocks) or trials % 2 or trials < 2:
        raise ValueError("replication requires complete blocks and balanced dose trials")
    results = {}
    for length in lengths:
        medians, gross, parity, slo = [], [], True, True
        for block in blocks:
            for t in range(trials):
                rows = [p[f"{length}-{t}-{d}"] for p in block for d in DOSES]
                parity &= len({signature(row) for row in rows}) == 1
                slo &= all(row["workflow_ms"] <= 1000 * ROUNDS
                           and max(r["resume_ms"] for r in row["resumes"].values()) <= 100 for row in rows)
            medians.append([median(p[f"{length}-{t}-{ROUNDS}"]["workflow_ms"]
                                   - p[f"{length}-{t}-0"]["workflow_ms"] for t in range(trials))
                            for p in block])
            gross.append([median(block[a][f"{length}-{t}-{ROUNDS}"]["workflow_ms"]
                                 - block[b][f"{length}-{t}-{ROUNDS}"]["workflow_ms"]
                                 for t in range(trials)) for a, b in ((0, 1), (3, 2))])
        effects = [[m[0]-m[1], m[3]-m[2]] for m in medians]
        null = [abs(a[i]-b[j]) for x, a in enumerate(medians) for b in medians[x:]
                for i in range(4) for j in range(4)
                if POOLS[i] == POOLS[j] and (a is not b or i < j)]
        floor = max(FLOOR_MS, *null)
        results[length] = dict(effects_ms=effects, process_dose_medians_ms=medians,
                               high_dose_gross_savings_ms=gross,
                               floor_ms=floor, parity=parity, slo=slo,
                               passed=parity and slo and min(v for pair in effects for v in pair) > floor)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--port", type=int, default=18881)
    p.add_argument("--track", required=True, choices=("a", "b"))
    p.add_argument("--replicate", action="store_true", help="late queue witness or two balanced process blocks")
    p.add_argument("--holdout", action="store_true", help="new lengths and fixed tool clock; requires --replicate")
    p.add_argument("--profile-seconds", type=int, default=35)
    args = p.parse_args()
    if args.holdout and not args.replicate:
        p.error("--holdout requires --replicate")
    args.model = args.model.resolve(strict=True)
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True)
    args.ready_timeout = 40
    lengths = (1648, 1744) if args.track == "a" and args.replicate else LENGTHS
    if args.holdout:
        lengths = (1664, 1808) if args.track == "a" else HOLDOUT_LENGTHS
    steps = 26 if args.track == "a" and args.replicate else 1
    trials = 4 if args.track == "b" and args.replicate else TRIALS
    dump(args.out_dir / "protocol.json", dict(track=args.track, model=str(args.model),
         lengths=lengths, trials=trials, rounds=ROUNDS, doses=DOSES, process_pool_order=POOLS,
         witness_consecutive_steps=steps, process_blocks=2 if args.track == "b" and args.replicate else 1,
         tool_ns_after_decoder_barrier=TOOL_NS if args.track == "a" and args.holdout else None,
         profile_seconds=args.profile_seconds,
         holdout=args.holdout,
         resume_slo_ms=100,
         minimum_floor_ms=FLOOR_MS, planner=False))
    if args.track == "a":
        out = args.out_dir / "event"
        print("A: waiting for real decode-step queue witnesses", flush=True)
        rows, _ = run(args, out, 4096, dtype="bfloat16", profile_kv=False,
                      kv_collect=lambda port, dst: collect_a(
                          port, dst, lengths=lengths, steps=steps, fixed_tool=args.holdout),
                      extra_args=(*A_FLAGS, "--decode-log-interval", "1"))
        queues = queue_times((out / "server.log").read_text())
        pairs = []
        for length in lengths:
            for trial in range(TRIALS):
                ids = [f"a-{length}-{trial}-{p}" for p in (0, 10)]
                a, b = (rows[rid] for rid in ids)
                ok = all(r.get("valid") and r["witness_to_submit_ms"] <= 5 for r in (a, b))
                metric = [r.get("tool_to_first_ms") if args.holdout else r.get("target", {}).get("ttft_ms")
                          for r in (a, b)]
                pairs.append(dict(length=length, trial=trial, reconstructed=ok,
                                  parity=a.get("signature") == b.get("signature") and ok,
                                  flipped=ok and not a["target_first"] and b["target_first"],
                                  resume_ttft_ms=[r.get("target", {}).get("ttft_ms") for r in (a, b)],
                                  tool_to_first_ms=metric if args.holdout else None,
                                  slo=ok and all(0 <= value <= 100 for value in metric),
                                  queue_ms=[queues.get(rid) for rid in ids],
                                  workflow_gain_ms=a["workflow_ms"]-b["workflow_ms"] if ok else None))
        dump(args.out_dir / "summary.json", pairs)
        return
    mechanisms = []
    for slots in (4096, 8192):
        out = args.out_dir / f"profile-{slots}"
        print(f"B: count actual H→D restore windows at capacity {slots}", flush=True)
        windows, copies = run(args, out, slots, dtype="bfloat16",
                              extra_args=("--attention-backend", "flashinfer"),
                              kv_collect=lambda port, dst: collect_b(port, dst, profile=True, lengths=lengths))
        profile_coverage(out / "cuda.sqlite", windows)
        mechanisms.append({length: {dose: sum(copies[f"{length}-0-{dose}/{i}"]["bytes"] > 0
                                              for i in range(ROUNDS)) for dose in DOSES}
                           for length in lengths})
    valid = all(mechanisms[0][l] == {0: 0, ROUNDS: ROUNDS} and mechanisms[1][l] == {0: 0, ROUNDS: 0}
                for l in lengths)
    dump(args.out_dir / "mechanism.json", {"passed": valid, "restore_counts": mechanisms})
    if not valid:
        return
    blocks = []
    # Alternate which capacity starts; normalize back to POOLS for scoring.
    for block in range(2 if args.replicate else 1):
        order = POOLS if block == 0 else (8192, 4096, 4096, 8192)
        stages = []
        for period, slots in enumerate(order):
            print(f"B: unprofiled block {block} process {period} at capacity {slots}", flush=True)
            out = args.out_dir / f"plain-{block}-{period}-{slots}"
            with server(args, out, slots):
                generate(args.port, 16000, 128, 8)
                stages.append(collect_b(args.port, out, period=period, trials=trials, lengths=lengths))
        blocks.append(stages if block == 0 else [stages[i] for i in (1, 0, 3, 2)])
    dump(args.out_dir / "summary.json",
         assess_replication(blocks, trials=trials, lengths=lengths) if args.replicate else assess_b(blocks[0]))


if __name__ == "__main__":
    main()
