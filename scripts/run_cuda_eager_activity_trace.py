#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Paired CPU submission / CUDA kernel activity audit for paced eager Flash."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3
from statistics import mean
import subprocess
import sys

import run_cuda_graph_balanced_residency as balanced
import run_cuda_graph_paced_residency as paced


CASES = ((1, 6), (6, 3))  # family, first of two adjacent segments
SEGMENT = 1600
REPEATS = 3
MIN_DELTA_NS = 2_000


class Trace:
    def __init__(self, torch, first, outside):
        self.torch = torch
        self.outside = outside
        self.slots = range(first, first + 2 * SEGMENT)
        if outside:
            torch.cuda.profiler.start()

    def measure(self, slot, attention, shape, fixture, hit, fence):
        if not self.outside and slot == self.slots.start:
            self.torch.cuda.profiler.start()
        with self.torch.cuda.nvtx.range(f"routeinfra/request/{slot}"):
            result = attention(shape, fixture, hit)
            fence()
        if not self.outside and slot == self.slots.stop - 1:
            self.torch.cuda.profiler.stop()
        return result

    def finish(self):
        if self.outside:
            self.torch.cuda.profiler.stop()
        return {"first": self.slots.start, "stop": self.slots.stop}


def worker(case, repeat, profile, outside):
    family, first = CASES[case]
    return paced.worker(family, 3167 + repeat, shapes=balanced.FAMILIES[family][:2],
                        workloads=balanced.workloads(family),
                        order=[("short", "eager", profile)],
                        observer_factory=lambda torch, _: Trace(torch, first * SEGMENT, outside))


def decompose(kernels, sync):
    # (device start, device end, host launch start, host launch end, kernel name)
    ks = sorted(kernels)
    if len(ks) != 4 or len(sync) != 1 or any(k[1] <= k[0] for k in ks):
        return None
    if any(a[1] > b[0] for a, b in zip(ks, ks[1:])):
        return None
    return {
        "kernel_ns": sum(k[1] - k[0] for k in ks),
        "gap_ns": sum(b[0] - a[1] for a, b in zip(ks, ks[1:])),
        "gap_before_launch_ns": sum(max(0, min(b[0], b[2]) - a[1])
                                    for a, b in zip(ks, ks[1:])),
        "launch_api_ns": sum(k[3] - k[2] for k in ks),
        "launch_span_ns": max(k[3] for k in ks) - min(k[2] for k in ks),
        "sync_api_ns": sync[0][1] - sync[0][0],
    }


def read_trace(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        ranges = defaultdict(list)
        for start, end, tid, text in conn.execute(
            """SELECT n.start,n.end,n.globalTid,coalesce(n.text,s.value)
               FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id
               WHERE coalesce(n.text,s.value) LIKE 'routeinfra/request/%'
               ORDER BY n.start"""
        ):
            if end is not None:
                ranges[tid].append((start, end, int(text.rsplit("/", 1)[1])))
        starts = {tid: [r[0] for r in rs] for tid, rs in ranges.items()}

        def request(tid, start, end):
            if tid not in ranges:
                return None
            i = bisect_right(starts[tid], start) - 1
            if i >= 0 and end <= ranges[tid][i][1]:
                return ranges[tid][i][2]
            return None

        launches, syncs = defaultdict(list), defaultdict(list)
        for start, end, tid, name in conn.execute(
            """SELECT r.start,r.end,r.globalTid,s.value FROM CUPTI_ACTIVITY_KIND_RUNTIME r
               JOIN StringIds s ON r.nameId=s.id WHERE s.value LIKE 'cudaDeviceSynchronize%'"""
        ):
            slot = request(tid, start, end)
            if slot is not None:
                syncs[slot].append((start, end))
        for start, end, a, b, tid, name in conn.execute(
            """SELECT k.start,k.end,r.start,r.end,r.globalTid,s.value
               FROM CUPTI_ACTIVITY_KIND_KERNEL k
               JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.correlationId=k.correlationId
               JOIN StringIds s ON k.shortName=s.id"""
        ):
            slot = request(tid, a, b)
            if slot is not None:
                launches[slot].append((start, end, a, b, name))
    rows, names = {}, Counter()
    for slot, ks in launches.items():
        result = decompose(ks, syncs[slot])
        if result is not None:
            rows[slot] = result
            names.update(k[4] for k in ks)
    return rows, names


def collect(out, case, repeat, profile, outside):
    stem = out / f"case-{case}-repeat-{repeat}-{'trace' if profile else 'off'}"
    cmd = [sys.executable, __file__, "--worker", str(case), str(repeat), str(int(profile))]
    if outside:
        cmd.append("--capture-outside-queue")
    if profile:
        cmd = ["nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
               "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
               "--output", str(stem), *cmd]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    stdout = proc.stdout.splitlines()
    payload = next((line for line in stdout if line.startswith('{"family":')), None)
    if proc.returncode or payload is None:
        raise ValueError(f"worker status={proc.returncode}: {(proc.stderr + proc.stdout)[-1800:]}")
    row = json.loads(payload)
    row["tool_log"] = (proc.stderr + "\n".join(line for line in stdout if line != payload))[-4000:]
    with gzip.open(stem.with_suffix(".json.gz"), "wt", encoding="utf-8") as stream:
        json.dump(row, stream, separators=(",", ":"))
    cell = row["cells"][0]
    result = {"requests": len(cell["rows"]), "valid": balanced.passes(cell),
              "correctness_checks": cell["correctness_checks"], "segments": [],
              "torch": row["torch"], "device": row["device"]}
    first = CASES[case][1]
    if profile:
        subprocess.run(["nsys", "export", "--type", "sqlite", "--output",
                        str(stem.with_suffix(".sqlite")), str(stem.with_suffix(".nsys-rep"))],
                       check=True, capture_output=True, text=True, timeout=90)
        activity, names = read_trace(stem.with_suffix(".sqlite"))
        result["kernel_names"] = names
    for segment in (first, first + 1):
        # Common support in both modes; exclude the profiler start/stop slots.
        indices = range(segment * SEGMENT + 1, (segment + 1) * SEGMENT - 1)
        segment_row = {"segment": segment,
                       "service_ns": mean(cell["rows"][i][4] * 1e9 for i in indices)}
        if profile:
            matched = [activity[i] for i in indices if i in activity]
            segment_row["correlation_coverage"] = len(matched) / len(indices)
            if len(matched) >= 0.99 * len(indices):
                segment_row.update({k: mean(r[k] for r in matched) for k in matched[0]})
        result["segments"].append(segment_row)
    return result


def compare(runs, case):
    audit = []
    for j in (0, 1):
        by_arm = {arm: [(i, v["segments"][j]) for i, r in enumerate(runs)
                        if (v := r.get(arm, {})).get("valid")] for arm in ("trace", "off")}
        traced = [(i, v) for i, v in by_arm["trace"] if "kernel_ns" in v]
        item = {"segment": CASES[case][1] + j}
        if len(by_arm["off"]) == REPEATS:
            off = [v["service_ns"] for _, v in by_arm["off"]]
            item["off_range_ns"] = max(off) - min(off)
        if len(traced) == REPEATS:
            fast, *_, slow = sorted(traced, key=lambda r: r[1]["service_ns"])
            delta = {k: slow[1][k] - fast[1][k] for k in slow[1]
                     if k not in ("segment", "correlation_coverage")}
            item.update({"fast_repeat": fast[0], "slow_repeat": slow[0], "delta_ns": delta,
                         "diagnostic": delta["service_ns"] >= MIN_DELTA_NS})
        audit.append(item)
    return audit


def run(out, outside):
    out.mkdir(parents=True)
    write = paced.shared._write_json
    write(out / "protocol.json", {
        "cases": CASES, "segment_requests": SEGMENT, "repeats": REPEATS,
        "min_delta_ns": MIN_DELTA_NS, "require_complete_repeats": True,
        "minimum_correlated_fraction": 0.99, "exclude_edge_slots": True,
        "capture_outside_queue": outside,
        "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (Path(__file__), Path(paced.__file__), Path(balanced.__file__),
                              Path(paced.shared.__file__))}})
    cases = []
    for case in range(len(CASES)):
        runs = []
        for i in range(REPEATS):
            pair = {}
            for profile in ((False, True) if (case + i) % 2 == 0 else (True, False)):
                arm = "trace" if profile else "off"
                try:
                    pair[arm] = collect(out, case, i, profile, outside)
                except (subprocess.SubprocessError, ValueError, sqlite3.Error) as exc:
                    pair[arm] = {"error": str(exc)}
                print(f"{case=} {i=} {arm}: {pair[arm].get('error', 'complete')}", flush=True)
            runs.append(pair)
        cases.append({"case": CASES[case], "runs": runs, "audit": compare(runs, case)})
    write(out / "summary.json", {"cases": cases, "llm_calls": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--worker", type=int, nargs=3)
    group.add_argument("--output", type=Path)
    parser.add_argument("--capture-outside-queue", action="store_true")
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(*args.worker, args.capture_outside_queue), separators=(",", ":")))
    else:
        run(args.output, args.capture_outside_queue)
