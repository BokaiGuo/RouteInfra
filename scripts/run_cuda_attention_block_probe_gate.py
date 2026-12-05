#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Calibrate candidate value before paying for a feedback-LLM trial."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

from run_cuda_graph_residency_lifecycle import _json


FAMILIES = (
    (48, 80, 112, 512),   # calibration only
    (56, 88, 120, 1152),
    (64, 96, 128, 512),
    (72, 104, 136, 128),
)
SEEDS = (137, 271, 809)
ACTIONS = ("eager", "fixed", "on_demand")
PATTERNS = ("clustered", "spread")
ARRIVAL_S = 0.0005
TTL = 2
TRACES_PER_LIFECYCLE = 8
SLO_S = 0.020
EXTRA_BYTES = 16 * 1024**2


def trace(family, pattern):
    a, b, c, count = FAMILIES[family]
    if pattern == "clustered":
        return (a,) * count + (b,) * count + (c,) * count
    if pattern == "spread":
        return (a, b, c) * count
    raise ValueError(pattern)


def route(action, resident, last, slot, shape, target, streak):
    """The graph may bind only the calibrated target, never arbitrary shapes."""
    expire = action == "on_demand" and resident and slot - last > TTL
    if action == "eager" or shape != target:
        return "eager", expire
    if resident and not expire:
        return "replay", False
    return ("capture" if action == "on_demand" and streak >= 2 else "eager"), expire


def service_latency_s(event_latency_s, inline_capture_s=0.0):
    """Include request-path capture stalls in the affected request's latency."""
    return event_latency_s + inline_capture_s


def worker(family, pattern, seed, action):
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    sequence = trace(family, pattern)
    sizes = sorted(set(sequence))
    target = sizes[0]  # deterministic tie-break on the public shape histogram
    gen = torch.Generator(device="cuda").manual_seed(seed)
    width = 256

    def tensor(*shape):
        return torch.randn(shape, generator=gen, device="cuda", dtype=torch.float16)

    qkv_weight = tensor(3 * width, width) / 16
    proj_weight = tensor(width, width) / 16
    banks = {s: (tensor(1, s, width), tensor(1, s, width)) for s in sizes}
    static = {s: bank[0].clone() for s, bank in banks.items()}

    def block(x):
        n = F.layer_norm(x, (width,))
        q, k, v = (t.view(1, x.shape[1], 4, 64).transpose(1, 2)
                   for t in F.linear(n, qkv_weight).chunk(3, dim=-1))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return x + F.linear(y.transpose(1, 2).reshape_as(x), proj_weight)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def capture():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = block(static[target])
        return graph, output

    # Validate both value banks on every eager shape against math SDPA.
    # Also validate replay from dirty buffers in a separate disposable graph.
    with torch.inference_mode():
        with sdpa_kernel(SDPBackend.MATH):
            refs = {s: tuple(block(x) for x in bank) for s, bank in banks.items()}
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            with torch.cuda.stream(stream):
                for s in sizes:
                    for i, x in enumerate(banks[s]):
                        torch.testing.assert_close(block(x), refs[s][i], atol=.006, rtol=.006)
            torch.cuda.synchronize()
            if action != "eager":
                disposable, output = capture()
                for i, x in enumerate(banks[target]):
                    static[target].copy_(x)
                    disposable.replay()
                    torch.testing.assert_close(output, refs[target][i], atol=.006, rtol=.006)
                del disposable, output
            del refs
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            graph = output = None
            setup = 0.0
            capture_memory_delta = 0
            if action == "fixed":
                start = time.perf_counter()
                before_capture = torch.cuda.memory_allocated()
                graph, output = capture()
                torch.cuda.synchronize()
                setup = time.perf_counter() - start
                capture_memory_delta = max(
                    0, torch.cuda.memory_allocated() - before_capture
                )

            paths = Counter()
            latency, capture_latency, busy, inline = [], [], 0.0, 0.0
            trace_busy = []
            last, streak = -1, 0
            epoch = time.perf_counter()
            slot = 0
            # One process models one resident serving lifetime: fixed capture is
            # paid once, while the same trace distribution is replayed repeatedly.
            # Requests in each trace are submitted as a burst; CUDA events measure
            # device service time, and synchronized trace wall includes Python
            # dispatch plus input-buffer writes.
            for _ in range(TRACES_PER_LIFECYCLE):
                trace_start = time.perf_counter()
                trace_events = []
                for s in sequence:
                    streak = streak + 1 if s == target else 0
                    path, expired = route(
                        action, graph is not None, last, slot, s, target, streak
                    )
                    if expired:
                        graph = output = None
                        paths["evicted"] += 1
                    static[s].copy_(banks[s][slot % 2])
                    inline_request = 0.0
                    if path == "capture":
                        torch.cuda.synchronize()
                        capture_start = time.perf_counter()
                        before_capture = torch.cuda.memory_allocated()
                        graph, output = capture()
                        torch.cuda.synchronize()
                        inline_request = time.perf_counter() - capture_start
                        inline += inline_request
                        capture_memory_delta = max(
                            capture_memory_delta,
                            torch.cuda.memory_allocated() - before_capture,
                        )
                    start_event = torch.cuda.Event(enable_timing=True)
                    end_event = torch.cuda.Event(enable_timing=True)
                    start_event.record()
                    if path in ("capture", "replay"):
                        graph.replay()
                        last = slot
                    else:
                        block(static[s])
                    end_event.record()
                    trace_events.append(
                        (start_event, end_event, inline_request, path == "capture")
                    )
                    paths[path] += 1
                    slot += 1
                torch.cuda.synchronize()
                trace_finish = time.perf_counter()
                elapsed = trace_finish - trace_start
                busy += elapsed
                trace_busy.append(elapsed)
                for start, end, inline_time, is_capture in trace_events:
                    request_latency = service_latency_s(
                        start.elapsed_time(end) / 1000.0, inline_time
                    )
                    latency.append(request_latency)
                    if is_capture:
                        capture_latency.append(request_latency)
            finish = time.perf_counter()
    return {
        "family": family, "pattern": pattern, "seed": seed, "action": action,
        "paths": dict(paths), "request_count": len(latency), "correct_preflight": True,
        "p99_s": sorted(latency)[math.ceil(.99 * len(latency)) - 1],
        "max_request_latency_s": max(latency),
        "capture_request_count": len(capture_latency),
        "capture_request_max_latency_s": max(capture_latency, default=0.0),
        "latency_metric": "per-request CUDA-event time plus inline capture stall",
        "busy_s": busy, "fixed_setup_s": setup, "inline_capture_s": inline,
        "trace_elapsed_s": finish - epoch, "trace_reuses": TRACES_PER_LIFECYCLE,
        "trace_busy_s": trace_busy,
        "cost_s": busy + setup,
        "capture_memory_delta_bytes": capture_memory_delta,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "torch": torch.__version__, "cuda": torch.version.cuda,
    }


def contrast(parent, candidate):
    if not parent.get("correct_preflight") or not candidate.get("correct_preflight"):
        return {"eligible": False, "reason": "execution_or_validation_failed"}
    extra = candidate.get("capture_memory_delta_bytes", 0)
    capture_tail = candidate.get("capture_request_max_latency_s", 0.0)
    eligible = (
        max(parent["p99_s"], candidate["p99_s"]) <= SLO_S
        and capture_tail <= SLO_S
        and extra <= EXTRA_BYTES
    )
    reuse_frontier = []
    if "trace_busy_s" in parent and "trace_busy_s" in candidate:
        for horizon in range(1, min(len(parent["trace_busy_s"]),
                                    len(candidate["trace_busy_s"])) + 1):
            gross = sum(parent["trace_busy_s"][:horizon]) - sum(
                candidate["trace_busy_s"][:horizon]
            )
            reuse_frontier.append({
                "trace_reuses": horizon,
                "net_saving_s": gross - candidate.get("fixed_setup_s", 0.0),
                "gate_pass": eligible,
            })
    return {"eligible": eligible, "capture_memory_delta_bytes": extra,
            "saving_s": parent["cost_s"] - candidate["cost_s"],
            "capture_tail_s": capture_tail,
            "reuse_frontier": reuse_frontier}


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    _json(out / "protocol.json", {
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "gpu": subprocess.check_output(["nvidia-smi", "-L"], text=True).strip(),
        "families": FAMILIES, "calibration": [0], "evaluation": [1, 2, 3],
        "actions": ACTIONS, "seeds": SEEDS, "trace_reuses": TRACES_PER_LIFECYCLE,
        "arrival_s": None, "request_pattern": "synchronized GPU bursts",
        "ttl_slots": TTL,
        "p99_slo_s": SLO_S, "extra_peak_limit_bytes": EXTRA_BYTES,
        "primary": "eight-trace lifecycle worker wall plus one up-front capture, no double billing",
        "secondary": "measured per-trace paired prefix frontier; fixed capture charged once",
        "advancement_rule": "require a held-out matched sibling pair where positive "
        "gate-passing value changes to no value in all three repeats; paired results "
        "are feasibility evidence, not paid-search net",
        "scope": "one serial process, synchronized synthetic attention-block bursts; "
        "CUDA-event per-request service time, no queue contention or model planner",
    })
    rows = []
    for family in range(len(FAMILIES)):
        for pattern in PATTERNS:
            for seed in SEEDS:
                actions = list(ACTIONS)
                random.Random(seed + family * 1000 + (pattern == "spread")).shuffle(actions)
                receipts = {}
                for action in actions:
                    start = time.perf_counter()
                    try:
                        proc = subprocess.run(
                            [sys.executable, __file__, "--worker", str(family),
                             pattern, str(seed), action],
                            capture_output=True, text=True, timeout=90, check=True,
                        )
                        row = json.loads(proc.stdout)
                    except (subprocess.SubprocessError, ValueError) as error:
                        row = {"correct_preflight": False, "error": str(error),
                               "stderr": (getattr(error, "stderr", None) or "")[-4000:]}
                    row["measurement_wall_s"] = time.perf_counter() - start
                    receipts[action] = row
                    _json(out / f"f{family}-{pattern}-{seed}-{action}.json", row)
                rows.append({"family": family, "pattern": pattern, "seed": seed,
                             "order": actions,
                             "contrasts": {a: contrast(receipts["eager"], receipts[a])
                                           for a in ACTIONS[1:]}})
                print(f"{family=} {pattern=} {seed=} {rows[-1]['contrasts']}", flush=True)
    _json(out / "summary.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.worker:
        family, pattern, seed, action = args.worker
        print(json.dumps(worker(int(family), pattern, int(seed), action)))
    elif args.output:
        run(args.output.resolve())
    else:
        parser.error("--output required")
