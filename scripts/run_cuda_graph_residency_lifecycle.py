#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Measure one-time Graph prewarm against eager over repeated GPU request bursts."""

from __future__ import annotations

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

SHAPES = (512, 768, 1024, 1280, 1536)
CALIBRATION_COUNTS = (32, 64, 128, 64, 32)
EVAL_COUNTS = (
    (32, 64, 128, 64, 32),
    (16, 32, 160, 64, 32),
    (16, 32, 96, 64, 32),
)
TARGET_SHAPE = SHAPES[max(range(len(CALIBRATION_COUNTS)),
                           key=lambda i: (CALIBRATION_COUNTS[i], -SHAPES[i]))]
TRACES_PER_LIFECYCLE = 16
PROJECTED_LIFECYCLES = 100
HEADS, HEAD_DIM = 8, 64
WARMUP = 8
P99_SLO_S = 0.020
EXTRA_MEMORY_LIMIT = 16 * 1024**2
REPEATS = 3
SEEDS = (431, 947, 2029)


def _json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _smooth_order(counts: tuple[int, ...]) -> tuple[int, ...]:
    total = sum(counts)
    current = [0] * len(counts)
    order = []
    for _ in range(total):
        current = [a + b for a, b in zip(current, counts, strict=True)]
        selected = max(range(len(counts)), key=lambda i: (current[i], -i))
        order.append(SHAPES[selected])
        current[selected] -= total
    return tuple(order)


def trace(counts: tuple[int, ...], pattern: str) -> tuple[int, ...]:
    if len(counts) != len(SHAPES) or any(n < 0 for n in counts):
        raise ValueError("invalid per-shape request counts")
    if pattern == "clustered":
        return tuple(s for s, n in zip(SHAPES, counts, strict=True) for _ in range(n))
    if pattern == "spread":
        return _smooth_order(counts)
    raise ValueError(pattern)


def _reference(torch, qkv):
    q, k, v = (x.float() for x in qkv)
    mask = torch.ones((q.shape[-2], q.shape[-2]), device=q.device,
                      dtype=torch.bool).triu(1)
    return ((q @ k.transpose(-2, -1) * (HEAD_DIM ** -0.5))
            .masked_fill_(mask, float("-inf")).softmax(-1) @ v)


def _assert_close(torch, actual, expected):
    torch.testing.assert_close(actual.float(), expected, atol=0.003, rtol=0.003)


def _worker(family: int, pattern: str, seed: int, arm: str) -> dict:
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention as sdpa

    counts = EVAL_COUNTS[family]
    request_trace = trace(counts, pattern)
    torch.backends.cuda.matmul.allow_tf32 = False
    generator = torch.Generator(device="cuda").manual_seed(seed + family * 1009)
    sources = {
        size: tuple(torch.randn((1, HEADS, size, HEAD_DIM), device="cuda",
                                dtype=torch.float16, generator=generator)
                    for _ in range(3))
        for size in SHAPES
    }
    inputs = {size: tuple(x.clone() for x in qkv) for size, qkv in sources.items()}
    alternate_sources = {size: tuple(-x for x in qkv) for size, qkv in sources.items()}
    references = {size: _reference(torch, qkv) for size, qkv in sources.items()}
    alternate_references = {
        size: _reference(torch, qkv) for size, qkv in alternate_sources.items()
    }
    graph = static_qkv = graph_output = None
    capture_wall_s = 0.0
    torch.cuda.synchronize()
    start_allocated = torch.cuda.memory_allocated()
    if arm == "graph":
        static_qkv = inputs[TARGET_SHAPE]
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            for _ in range(WARMUP):
                sdpa(*static_qkv, is_causal=True)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            capture_start = time.perf_counter()
            with torch.cuda.graph(graph):
                graph_output = sdpa(*static_qkv, is_causal=True)
            graph.replay()
            torch.cuda.synchronize()
            capture_wall_s = time.perf_counter() - capture_start
        _assert_close(torch, graph_output, references[TARGET_SHAPE])
        for dst, src in zip(inputs[TARGET_SHAPE], alternate_sources[TARGET_SHAPE], strict=True):
            dst.copy_(src)
        graph.replay()
        torch.cuda.synchronize()
        _assert_close(torch, graph_output, alternate_references[TARGET_SHAPE])
        for dst, src in zip(inputs[TARGET_SHAPE], sources[TARGET_SHAPE], strict=True):
            dst.copy_(src)
        graph.replay()
        torch.cuda.synchronize()
    graph_cache_allocated_delta = torch.cuda.memory_allocated() - start_allocated

    # Warm the eager path for every shape in both arms. Capture is completed
    # before request arrivals and is charged once per worker lifecycle.
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for size in SHAPES:
            for _ in range(WARMUP):
                sdpa(*inputs[size], is_causal=True)
        torch.cuda.synchronize()

        trace_wall = []
        event_latencies = []
        route_counts = Counter()
        for _ in range(TRACES_PER_LIFECYCLE):
            # All requests in a trace arrive as one burst. They share the same
            # arrival instant; CUDA events measure their real stream queueing.
            base = torch.cuda.Event(enable_timing=True)
            base.record()
            wall_start = time.perf_counter()
            events = []
            for request_index, size in enumerate(request_trace):
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record()
                bank = sources if request_index % 2 == 0 else alternate_sources
                for dst, src in zip(inputs[size], bank[size], strict=True):
                    dst.copy_(src)
                if arm == "graph" and size == TARGET_SHAPE:
                    graph.replay()
                    route_counts["graph_replay"] += 1
                else:
                    sdpa(*inputs[size], is_causal=True)
                    route_counts["eager_fallback" if arm == "graph" else "eager"] += 1
                end.record()
                events.append((begin, end))
            torch.cuda.synchronize()
            trace_wall.append(time.perf_counter() - wall_start)
            event_latencies.extend(
                max(0.0, base.elapsed_time(end)) / 1000
                for _begin, end in events
            )
    allocated_delta = torch.cuda.max_memory_allocated() - start_allocated
    sorted_latency = sorted(event_latencies)
    p99 = sorted_latency[math.ceil(0.99 * len(sorted_latency)) - 1]
    return {
        "family": family, "pattern": pattern, "seed": seed, "arm": arm,
        "target_shape": TARGET_SHAPE, "trace_counts": dict(zip(map(str, SHAPES), counts)),
        "trace_count": len(request_trace), "traces_per_lifecycle": TRACES_PER_LIFECYCLE,
        "route_counts": dict(route_counts), "trace_wall_s": trace_wall,
        "mean_trace_wall_s": statistics.mean(trace_wall),
        "p99_gpu_queue_latency_s": p99, "capture_wall_s": capture_wall_s,
        "capture_amortized_per_trace_s": capture_wall_s / TRACES_PER_LIFECYCLE,
        "graph_cache_allocated_delta_bytes": graph_cache_allocated_delta,
        "peak_extra_allocated_bytes": allocated_delta,
        "correctness_preflight_passed": True,
        "runtime": {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                    "cuda": torch.version.cuda},
    }


def _run_worker(out, family, pattern, repeat, arm):
    seed = SEEDS[repeat]
    path = out / f"raw-f{family}-{pattern}-r{repeat}-{arm}.json"
    proc = subprocess.run(
        [sys.executable, __file__, "--worker", str(family), pattern, str(seed), arm],
        capture_output=True, text=True, timeout=180, check=False,
    )
    if proc.returncode:
        row = {"family": family, "pattern": pattern, "repeat": repeat,
               "arm": arm, "correctness_preflight_passed": False,
               "error": proc.stderr[-4000:]}
    else:
        row = json.loads(proc.stdout)
        row["repeat"] = repeat
    _json(path, row)
    return row


def run(out: Path):
    out.mkdir(parents=True, exist_ok=False)
    if len(SEEDS) != REPEATS:
        raise ValueError("one independent seed is required for each repeat")
    protocol = {
        "schema": "routeinfra.cuda-graph-residency-lifecycle.v1",
        "status": "mechanism_gate_before_llm_comparison",
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "gpu": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,uuid,driver_version",
             "--format=csv,noheader"], text=True).strip(),
        "calibration_shape_counts": dict(zip(map(str, SHAPES), CALIBRATION_COUNTS)),
        "prewarmed_shape": TARGET_SHAPE,
        "evaluation_counts": [dict(zip(map(str, SHAPES), row)) for row in EVAL_COUNTS],
        "trace_pair": "clustered vs smooth weighted round-robin; exact same shape multiset",
        "arrival_model": "all requests in each trace arrive as a synchronized burst",
        "deployment_lifecycle": {
            "capture": "once before first request, not on request path",
            "reuse": TRACES_PER_LIFECYCLE,
            "projection": PROJECTED_LIFECYCLES,
            "capture_cost": "charged once per lifecycle; not once per trace",
        },
        "metrics": ["per-trace host wall", "CUDA-event queue p99", "capture wall",
                    "peak allocated memory", "correctness"],
        "gates": {"p99_slo_s": P99_SLO_S, "extra_allocated_bytes": EXTRA_MEMORY_LIMIT},
        "analysis_unit": "trace family; repeated seeds/traces are measurement repeats",
        "scope": "fixed Flash SDPA; no model policy; burst microbenchmark, not serving trace",
    }
    _json(out / "protocol.json", protocol)
    print("Testing whether prewarmed Graph replay has a real gated payback region "
          "before spending LLM decision budget.", flush=True)
    rows = []
    for family in range(len(EVAL_COUNTS)):
        for pattern in ("clustered", "spread"):
            for repeat in range(REPEATS):
                arms = ("eager", "graph") if (family + repeat) % 2 == 0 else ("graph", "eager")
                pair = {}
                for arm in arms:
                    pair[arm] = _run_worker(out, family, pattern, repeat, arm)
                rows.append({"family": family, "pattern": pattern, "repeat": repeat,
                             "arms": pair})
                print(f"family={family} pattern={pattern} repeat={repeat} "
                      f"delta_ms={(pair['eager'].get('mean_trace_wall_s', 0) - pair['graph'].get('mean_trace_wall_s', 0))*1000:.3f}",
                      flush=True)
    pairs = []
    for row in rows:
        eager, graph = row["arms"]["eager"], row["arms"]["graph"]
        valid = all(x.get("correctness_preflight_passed") for x in (eager, graph))
        graph_gate = (
            valid
            and graph["p99_gpu_queue_latency_s"] <= P99_SLO_S
            and graph["graph_cache_allocated_delta_bytes"] <= EXTRA_MEMORY_LIMIT
        )
        if valid and graph_gate:
            gross = PROJECTED_LIFECYCLES * TRACES_PER_LIFECYCLE * (
                eager["mean_trace_wall_s"] - graph["mean_trace_wall_s"]
            )
            net = gross - PROJECTED_LIFECYCLES * graph["capture_wall_s"]
        else:
            gross = net = None
        pairs.append({
            "family": row["family"], "pattern": row["pattern"], "repeat": row["repeat"],
            "correct": valid, "graph_hard_gates_passed": graph_gate,
            "eager_mean_trace_wall_s": eager.get("mean_trace_wall_s"),
            "graph_mean_trace_wall_s": graph.get("mean_trace_wall_s"),
            "capture_once_per_lifecycle_s": graph.get("capture_wall_s"),
            "projected_gross_savings_s": gross,
            "projected_net_savings_s": net,
            "graph_p99_s": graph.get("p99_gpu_queue_latency_s"),
            "graph_cache_allocated_delta_bytes":
                graph.get("graph_cache_allocated_delta_bytes"),
            "graph_replays_per_lifecycle": graph.get("route_counts", {}).get("graph_replay"),
        })
    valid_net = [x["projected_net_savings_s"] for x in pairs
                 if x["projected_net_savings_s"] is not None]
    summary = {
        "schema": "routeinfra.cuda-graph-residency-lifecycle-summary.v1",
        "pairs": pairs,
        "n_pairs": len(pairs),
        "correct_pairs": sum(x["correct"] for x in pairs),
        "gate_pass_pairs": sum(x["graph_hard_gates_passed"] for x in pairs),
        "profitable_gate_pass_pairs": sum(
            x["graph_hard_gates_passed"] and x["projected_net_savings_s"] > 0
            for x in pairs if x["projected_net_savings_s"] is not None
        ),
        "mean_projected_net_savings_s": statistics.mean(valid_net) if valid_net else None,
        "limitations": [
            "Only three workload-family profiles and three timing repeats per profile.",
            "Requests are submitted as a synchronized burst; no production arrival process.",
            "Projected 100-lifecycle savings assumes identical future lifecycles and must not be called measured profit.",
            "Model decision costs are excluded; this is only a feasibility gate before LLM trials.",
        ],
    }
    _json(out / "summary.json", summary)
    print(f"Gate pass={summary['gate_pass_pairs']}/{summary['n_pairs']}; "
          f"profitable among gate-passing={summary['profitable_gate_pass_pairs']}.",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", nargs=4)
    args = parser.parse_args()
    if args.worker:
        family, pattern, seed, arm = args.worker
        print(json.dumps(_worker(int(family), pattern, int(seed), arm)))
    elif args.output:
        run(args.output.resolve())
    else:
        parser.error("--output required unless --worker is used")
