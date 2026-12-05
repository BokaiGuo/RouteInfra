#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Localize paced eager timing episodes without changing the Graph acceptance gate."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random
from statistics import mean, median
import subprocess
import sys
from time import perf_counter_ns, thread_time_ns

import run_cuda_graph_balanced_residency as balanced
import run_cuda_graph_paced_residency as paced


CASES = ((0, "long"), (1, "short"), (6, "short"))
SEGMENT = 1600
STRIDE = 32
ORDER = ("ABBA", "BAAB")
SLOW_S = 0.005
MIN_SAMPLE_NS = 2000
SCHEDSTAT = Path("/proc/thread-self/schedstat")


def sample_slots(count, seed):
    rng = random.Random(seed)
    return tuple(start + rng.randrange(min(STRIDE, count - start))
                 for start in range(0, count, STRIDE))


def schedstat():
    try:
        runtime, wait, slices = map(int, SCHEDSTAT.read_text().split())
    except (OSError, ValueError):
        return None
    return runtime, wait, slices


class Observer:
    def __init__(self, torch, count, seed):
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        self.start.record()
        self.end.record()
        torch.cuda.synchronize()
        self.slots = frozenset(sample_slots(count, seed))
        self.samples = {}
        self.scheduler = {}

    def measure(self, slot, attention, shape, fixture, hit, fence):
        section = slot // SEGMENT
        if section not in self.scheduler:
            self.scheduler[section] = schedstat()
        cpu0, wall0 = thread_time_ns(), perf_counter_ns()
        self.start.record()
        result = attention(shape, fixture, hit)
        self.end.record()
        wall1, cpu1 = perf_counter_ns(), thread_time_ns()
        fence()
        wall2, cpu2 = perf_counter_ns(), thread_time_ns()
        self.samples[slot] = (wall1 - wall0, wall2 - wall1,
                              cpu1 - cpu0, cpu2 - cpu1,
                              self.start.elapsed_time(self.end) * 1e6)
        return result

    def finish(self):
        last = schedstat()
        snapshots = list(self.scheduler.values()) + [last]
        return {"samples": self.samples, "schedstat_delta": [
            [y - x for x, y in zip(a, b, strict=True)] if a and b else None
            for a, b in zip(snapshots[:-1], snapshots[1:], strict=True)]}


def measure(index):
    family, pattern = CASES[index]
    seed = 3043 + index
    orientations = ORDER if index % 2 == 0 else ORDER[::-1]
    order = [(pattern, "eager", label == "B") for block in orientations for label in block]
    return paced.worker(
        family, seed, shapes=balanced.FAMILIES[family][:2],
        workloads=balanced.workloads(family), order=order,
        observer_factory=lambda torch, count: Observer(torch, count, seed))


def overhead(cells):
    if len(cells) != 4 or not all(balanced.passes(c) for c in cells):
        return None
    on = [c["service_s"] for c in cells if "telemetry" in c]
    off = [c["service_s"] for c in cells if "telemetry" not in c]
    if len(on) != 2 or len(off) != 2:
        raise ValueError("instrumentation block is not balanced")
    return mean(on) - mean(off)


def classify(values):
    submit, fence, _, _, stream = values
    total = submit + fence
    if total < MIN_SAMPLE_NS:
        return "sample_not_resolved"
    if stream >= 0.65 * total:
        return "stream_span"
    if stream <= 0.35 * total and submit >= 0.65 * total:
        return "host_submit"
    if stream <= 0.35 * total and fence >= 0.65 * total:
        return "host_fence"
    return "mixed"


def summarize(row):
    cells = row["cells"]
    blocks = [overhead(cells[i:i + 4]) for i in (0, 4)]
    measured = [(i, c) for i, c in enumerate(cells) if "telemetry" in c and balanced.passes(c)]
    comparisons = []
    for index, candidate in measured:
        refs = [(i, c) for i, c in measured if i != index]
        for s, start in enumerate(range(0, len(candidate["rows"]), SEGMENT)):
            stop = start + SEGMENT
            service = lambda c: sum(r[4] for r in c["rows"][start:stop])
            if not refs or service(candidate) - median(service(c) for _, c in refs) < SLOW_S:
                continue
            # Compare to a real matched window, closest to the other-window median.
            typical = median(service(c) for _, c in refs)
            ref_index, ref = min(refs, key=lambda pair: abs(service(pair[1]) - typical))
            a, b = candidate["telemetry"], ref["telemetry"]
            keys = [k for k in a["samples"] if start <= int(k) < stop]
            if set(a["samples"]) != set(b["samples"]) or not keys:
                raise ValueError("misaligned sampling grid")
            delta = [mean(a["samples"][k][j] - b["samples"][k][j] for k in keys)
                     for j in range(5)]
            comparisons.append({"window": index, "reference": ref_index, "segment": s,
                                "service_delta_s": service(candidate) - service(ref),
                                "sample_delta_ns": delta, "label": classify(delta),
                                "schedstat_candidate": a["schedstat_delta"][s],
                                "schedstat_reference": b["schedstat_delta"][s]})
    return {"overhead_s": blocks, "episodes": comparisons,
            "valid_windows": sum(balanced.passes(c) for c in cells),
            "requests": sum(len(c["rows"]) for c in cells),
            "correctness_checks": sum(c["correctness_checks"] for c in cells),
            "samples": sum(len(c["telemetry"]["samples"]) for _, c in measured)}


def run(out):
    out.mkdir(parents=True)
    write = paced.shared._write_json
    write(out / "protocol.json", {
        "cases": CASES, "families": balanced.FAMILIES, "segment": SEGMENT, "stride": STRIDE,
        "orders": ORDER, "segment_median_excess_s": SLOW_S, "min_sample_delta_ns": MIN_SAMPLE_NS,
        "dominance_fraction": 0.65,
        "sample_columns": ("submit_wall_ns", "fence_wall_ns", "submit_thread_cpu_ns",
                           "fence_thread_cpu_ns", "cuda_stream_span_ns"),
        "schedstat_columns": ("runtime_ns", "runqueue_wait_ns", "timeslices"),
        "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (
            Path(__file__), Path(paced.__file__), Path(balanced.__file__),
            Path(paced.shared.__file__))}})
    print("Measuring eager-only timing and separate instrumentation overhead.", flush=True)
    summaries = []
    for index in range(len(CASES)):
        try:
            proc = subprocess.run([sys.executable, __file__, "--worker", str(index)],
                                  check=True, capture_output=True, text=True, timeout=90)
            row = json.loads(proc.stdout)
            row["worker_stderr"] = proc.stderr[-4000:]
            result = summarize(row)
        except (subprocess.SubprocessError, ValueError) as exc:
            row = {"error": str(exc), "stderr": (exc.stderr or "")[-4000:]
                   if isinstance(exc, subprocess.CalledProcessError) else ""}
            result = {"error": row["error"]}
        with gzip.open(out / f"case-{index}.json.gz", "wt", encoding="utf-8") as stream:
            json.dump(row, stream, separators=(",", ":"))
        summaries.append({"case": CASES[index], **result})
        print(f"case {index}: {result.get('error', 'complete')}", flush=True)
    write(out / "summary.json", {"cases": summaries, "llm_calls": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--worker", type=int)
    group.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.worker is None:
        run(args.output)
    else:
        print(json.dumps(measure(args.worker), separators=(",", ":")))
