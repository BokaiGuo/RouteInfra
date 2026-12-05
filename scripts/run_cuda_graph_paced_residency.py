#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Paced, same-marginal Flash traces with a one-shot, one-slot Graph lease."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
from queue import SimpleQueue
import random
import statistics
import subprocess
import sys
from threading import Thread
from time import perf_counter, sleep

import run_cuda_action_shape_dispatch as shared


FAMILIES = ((144, 192, 6500), (536, 600, 7500), (1000, 1064, 256))
SEEDS = (2117, 2161, 2203)
PATTERNS = ("clustered", "spread")
ARMS = ("eager", "lease")
INTERVAL_S = 0.00015
SLO_S = 0.020
MAX_P99_SUBMIT_LAG_S = 0.002
EXTRA_MEMORY = 16 * 1024**2
MIN_NET_S = 0.005


def sequence(family, pattern):
    a, b, count = FAMILIES[family]
    if pattern == "clustered":
        return (a,) * count + (b,) * count
    if pattern == "spread":
        return (a, b) * count
    raise ValueError(pattern)


class Lease:
    """One prewarmed target; no recapture; expiry uses scheduled arrival slots."""

    def __init__(self, target):
        self.target = target
        self.last = 0

    def step(self, slot, shape):
        expired = self.target is not None and slot - self.last > 1
        if expired:
            self.target = None
        hit = self.target is not None and self.target == shape
        if hit:
            self.last = slot
        return hit, expired


class Recapture:
    """One target graph, admitted after two adjacent requests; bounded builds."""

    def __init__(self, target, limit):
        self.target, self.limit = target, limit
        self.last = -2
        self.active = False
        self.builds = 0

    def step(self, slot, shape):
        expired = self.active and slot - self.last > 1
        if expired:
            self.active = False
        build = False
        if shape == self.target:
            if not self.active and self.last == slot - 1 and self.builds < self.limit:
                self.active = build = True
                self.builds += 1
            self.last = slot
        return self.active and shape == self.target, expired, build


def p99(values):
    return sorted(values)[math.ceil(0.99 * len(values)) - 1]


def pin_thread(cpu):
    os.sched_setaffinity(0, {cpu})
    if os.sched_getaffinity(0) != {cpu}:
        raise RuntimeError(f"could not pin thread to CPU {cpu}")


def paced(values, execute, *, affinity=None):
    if affinity is None:
        return _paced(values, execute)
    consumer, producer = affinity
    original = os.sched_getaffinity(0)
    if consumer == producer or not {consumer, producer} <= original:
        raise ValueError("affinity requires two distinct allowed CPUs")
    try:
        pin_thread(consumer)
        return _paced(values, execute, producer_cpu=producer)
    finally:
        os.sched_setaffinity(0, original)


def _paced(values, execute, *, producer_cpu=None):
    queue = SimpleQueue()
    epoch = perf_counter() + 0.020

    def submit():
        if producer_cpu is not None:
            try:
                pin_thread(producer_cpu)
            except (OSError, RuntimeError) as error:
                queue.put(error)
                return
        for slot, shape in enumerate(values):
            due = epoch + slot * INTERVAL_S
            wait = due - perf_counter()
            if wait > 0:
                sleep(wait)
            queue.put((slot, shape, due, perf_counter()))

    producer = Thread(target=submit, daemon=True)
    producer.start()
    rows = []
    for _ in values:
        item = queue.get(timeout=5)
        if isinstance(item, Exception):
            producer.join()
            raise item
        slot, shape, due, submitted = item
        start = perf_counter()
        path, fixture = execute(slot, shape)
        end = perf_counter()
        rows.append((shape, path, submitted - due, start - submitted,
                     end - start, end - due, fixture))
    producer.join()
    return rows


def worker(family, seed, *, shapes=None, workloads=None, order=None, observer_factory=None,
           recapture_limit=5, pacer=paced):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention as sdpa

    torch.backends.cuda.matmul.allow_tf32 = False
    if shapes is None:
        target, other, _ = FAMILIES[family]
    else:
        target, other = shapes
    if workloads is None:
        workloads = {
            pattern: (sequence(family, pattern),
                      FAMILIES[family][2] if pattern == "clustered" else 1)
            for pattern in PATTERNS
        }
    rng = torch.Generator(device="cuda").manual_seed(seed)
    fixtures = {
        n: [tuple(torch.randn((1, shared.HEADS, n, shared.HEAD_DIM),
                              device="cuda", dtype=torch.float16, generator=rng)
                  for _ in range(3)) for _ in range(2)]
        for n in (target, other)
    }
    refs = {n: [shared._reference(tuple(x + 0.125 for x in src)) for src in sets]
            for n, sets in fixtures.items()}
    scratch = {n: tuple(torch.empty_like(x) for x in sets[0])
               for n, sets in fixtures.items()}
    fence = torch.cuda.synchronize

    def produce(source, destination):
        for x, dst in zip(source, destination, strict=True):
            torch.add(x, 0.125, out=dst)

    def eager(shape, fixture):
        produce(fixtures[shape][fixture], scratch[shape])
        return sdpa(*scratch[shape], is_causal=True)

    def cell(pattern, arm, instrument=False, affinity=None):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for n in fixtures:
                for _ in range(shared.WARMUP_ITERS):
                    result = eager(n, 0)
                shared._assert_close(result, refs[n][0])
        del result
        fence()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        resident = None
        capture_s = 0.0
        validated = 0
        def capture(fixture):
            bound = tuple(torch.empty_like(x) for x in scratch[target])
            produce(fixtures[target][fixture], bound)
            fence()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = sdpa(*bound, is_causal=True)
            return graph, bound, output

        if arm == "lease":
            start = perf_counter()
            resident = capture(0)
            resident[0].replay()
            fence()
            capture_s = perf_counter() - start

        def attention(shape, fixture, hit):
            if not hit:
                return eager(shape, fixture)
            graph, bound, output = resident
            produce(fixtures[shape][fixture], bound)
            graph.replay()
            return output

        # Both fixtures on every reachable execution path. Do not put FP32
        # oracle work or extra synchronizations in the paced request queue.
        for n in fixtures:
            for i in range(2):
                for hit in (False, True) if n == target and resident else (False,):
                    shared._assert_close(attention(n, i, hit), refs[n][i])
                    validated += 1
        fence()
        lease = Lease(target if resident else None)
        recapture = Recapture(target, recapture_limit) if arm == "recapture" else None
        builds = []
        occurrences = Counter()
        values, expected = workloads[pattern]
        observer = observer_factory(torch, len(values)) if instrument else None

        def execute(slot, shape):
            nonlocal resident
            if recapture is None:
                hit, expired = lease.step(slot, shape)
                build = False
            else:
                hit, expired, build = recapture.step(slot, shape)
            if expired:
                resident = None
            fixture = occurrences[shape] % 2
            occurrences[shape] += 1
            if build:
                start = perf_counter()
                resident = capture(fixture)
                builds.append((slot, perf_counter() - start))
            if observer is not None and slot in observer.slots:
                result = observer.measure(slot, attention, shape, fixture, hit, fence)
            else:
                result = attention(shape, fixture, hit)
                fence()
            del result
            return ("capture_replay" if build else "replay" if hit else
                    "evict_eager" if expired else "eager"), fixture

        rows = pacer(values, execute, affinity=affinity)
        telemetry = observer.finish() if observer is not None else None
        paths = Counter(row[1] for row in rows)
        if recapture is None:
            if paths["replay"] != (expected if arm == "lease" else 0):
                raise RuntimeError("replay count violates frozen path contract")
            if paths["evict_eager"] != int(arm == "lease"):
                raise RuntimeError("eviction count violates frozen path contract")
        else:
            # Validate both input fixtures on the same capture/replay path outside timing.
            resident = None
            resident = capture(0)
            for i in range(2):
                shared._assert_close(attention(target, i, True), refs[target][i])
                validated += 1
            fence()
            resident = None
        # Check again after eviction, on the same worker and buffers.
        for n in fixtures:
            for i in range(2):
                shared._assert_close(eager(n, i), refs[n][i])
                validated += 1
        fence()
        return {
            "pattern": pattern, "arm": arm, "capture_s": capture_s,
            "service_s": sum(row[4] for row in rows),
            "p99_from_due_s": p99([row[5] for row in rows]),
            "p99_submit_lag_s": p99([row[2] for row in rows]),
            "p99_queue_wait_s": p99([row[3] for row in rows]),
            "additional_allocated_bytes": torch.cuda.max_memory_allocated() - base,
            "paths": paths, "correctness_checks": validated, "rows": rows,
            **({"affinity": affinity} if affinity is not None else {}),
            **({"telemetry": telemetry} if telemetry is not None else {}),
            **({"inline_captures": builds} if recapture is not None else {}),
        }

    if order is None:
        order = [(p, a) for p in workloads for a in ARMS]
        random.Random(seed + family).shuffle(order)
    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        cells = [cell(*pair) for pair in order]
    return {"family": family, "seed": seed, "cells": cells,
            "device": torch.cuda.get_device_name(), "torch": torch.__version__}


def compare(parent, child):
    net = parent["service_s"] - child["service_s"] - child["capture_s"]
    clean = all(row["p99_submit_lag_s"] <= MAX_P99_SUBMIT_LAG_S
                and row["p99_from_due_s"] <= SLO_S for row in (parent, child))
    clean = clean and child["additional_allocated_bytes"] <= EXTRA_MEMORY
    return {"net_service_wall_s": net, "gates_pass": clean,
            "decision": ("lease" if net >= MIN_NET_S else
                         "eager" if net <= -MIN_NET_S else "undetermined") if clean else "invalid"}


def summarize(results):
    summary = {}
    for family in range(len(FAMILIES)):
        rows = [row for row in results if row["family"] == family]
        if sorted(row["seed"] for row in rows) != sorted(SEEDS):
            raise ValueError("missing or duplicate worker")
        summary[family] = {}
        for pattern in PATTERNS:
            audits = []
            for row in rows:
                cells = {c["arm"]: c for c in row["cells"] if c["pattern"] == pattern}
                audits.append({"seed": row["seed"], **compare(cells["eager"], cells["lease"])})
            summary[family][pattern] = {
                "repeats": audits,
                "median_net_service_wall_s": statistics.median(
                    a["net_service_wall_s"] for a in audits),
            }
    reversed_families = [
        i for i, cells in summary.items()
        if all(a["decision"] == "lease" for a in cells["clustered"]["repeats"])
        and all(a["decision"] == "eager" for a in cells["spread"]["repeats"])
    ]
    return {"families": summary, "reversed_families": reversed_families,
            "advance": len(reversed_families) >= 2, "llm_calls": 0}


def run(out):
    out.mkdir(parents=True)
    print(
        "Comparing eager with a one-slot, prewarmed Graph lease on paired "
        "same-marginal traces; measuring queueing, capture cost, correctness, "
        "and whether replay-distance reversal survives held-out families.",
        flush=True,
    )
    shared._write_json(out / "protocol.json", {
        "families": FAMILIES, "seeds": SEEDS, "interval_s": INTERVAL_S,
        "p99_slo_s": SLO_S, "p99_submit_lag_limit_s": MAX_P99_SUBMIT_LAG_S,
        "additional_allocated_bytes_limit": EXTRA_MEMORY, "minimum_net_s": MIN_NET_S,
        "arm": "single prewarmed first shape, one-slot idle TTL, no recapture",
        "advance": "stable reversal in >=2 families; all repeats must pass gates",
        "row_columns": ("shape", "path", "submit_lag_s", "queue_wait_s", "service_s",
                        "completion_from_due_s", "fixture"),
        "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (Path(__file__), Path(shared.__file__))},
    })
    results = []
    for family in range(len(FAMILIES)):
        for seed in SEEDS:
            path = out / f"family-{family}-seed-{seed}.json"
            try:
                proc = subprocess.run(
                    [sys.executable, __file__, "--worker", str(family), str(seed)],
                    check=True, capture_output=True, text=True, timeout=90,
                )
                row = json.loads(proc.stdout)
            except (subprocess.SubprocessError, ValueError) as error:
                shared._write_json(path, {"error": str(error),
                    "stderr": (error.stderr or "")[-4000:]
                    if isinstance(error, subprocess.CalledProcessError) else ""})
                raise
            shared._write_json(path, row)
            results.append(row)
            print(f"completed family={family} seed={seed}", flush=True)
    shared._write_json(out / "summary.json", summarize(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.add_mutually_exclusive_group(required=True)
    args.add_argument("--output", type=Path)
    args.add_argument("--worker", nargs=2, type=int)
    options = parser.parse_args()
    if options.worker:
        print(json.dumps(worker(*options.worker)))
    else:
        run(options.output)
