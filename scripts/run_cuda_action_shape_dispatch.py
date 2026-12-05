#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Measure Flash Attention under eager versus exact-shape Graph dispatch.

The operator implementation is fixed to Flash SDPA. The action policy uses a
small graph cache learned from a calibration trace: exact cache hits use
CUDA-Graph replay; all other lengths fall back to eager execution.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


CALIBRATION_COUNTS = {
    3100: 96,
    3104: 64,
    3108: 48,
    3112: 32,
}
TRACE_SHAPES = (3100, 3104, 3108, 3112, 3124, 3128)
TRACE_COUNTS = (
    (96, 64, 48, 32, 16, 0),
    (64, 64, 48, 32, 24, 24),
    (48, 48, 48, 40, 36, 36),
    (32, 32, 48, 48, 48, 48),
    (24, 24, 48, 48, 56, 56),
    (16, 16, 40, 40, 72, 72),
)
SEEDS = (61001, 61007, 61013)
CAPACITY = 2
HEADS = 8
HEAD_DIM = 64
WARMUP_ITERS = 8


def choose_cache(counts: dict[int, int], capacity: int) -> tuple[int, ...]:
    if capacity < 0:
        raise ValueError("cache capacity must be non-negative")
    return tuple(
        size for size, _count in sorted(
            counts.items(), key=lambda item: (-item[1], item[0])
        )[:capacity]
    )


def make_trace(counts: tuple[int, ...], seed: int) -> tuple[int, ...]:
    if len(counts) != len(TRACE_SHAPES) or any(count < 0 for count in counts):
        raise ValueError("trace counts must cover every configured shape")
    trace = [
        size
        for size, count in zip(TRACE_SHAPES, counts, strict=True)
        for _ in range(count)
    ]
    random.Random(seed).shuffle(trace)
    return tuple(trace)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _check_source_shape_novelty(root: Path) -> None:
    selected = set(CALIBRATION_COUNTS) | set(TRACE_SHAPES)
    archived: set[int] = set()
    for protocol_path in (root / "benchmark_results").glob("cuda-*/protocol.json"):
        try:
            protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for key in (
            "sizes", "test_sizes", "targets", "calibration", "target_sizes",
            "holdout", "evaluation_sizes", "evaluation_shapes",
        ):
            values = protocol.get(key)
            if isinstance(values, list):
                archived.update(v for v in values if type(v) is int)
            elif isinstance(values, dict):
                archived.update(v for v in values.values() if type(v) is int)
        for key in ("queues", "sizes_by_queue"):
            values = protocol.get(key)
            if isinstance(values, (list, tuple)):
                archived.update(
                    value for row in values if isinstance(row, (list, tuple))
                    for value in row if type(value) is int
                )
    overlap = sorted(selected & archived)
    if overlap:
        raise ValueError(f"shape values overlap prior CUDA protocol manifests: {overlap}")


def _reference(qkv: tuple[Any, Any, Any]) -> Any:
    import torch

    q, k, v = (tensor.float() for tensor in qkv)
    n = q.shape[-2]
    mask = torch.ones((n, n), device=q.device, dtype=torch.bool).triu(1)
    scores = (q @ k.transpose(-2, -1) * (HEAD_DIM ** -0.5)).masked_fill_(
        mask, float("-inf")
    )
    return scores.softmax(-1) @ v


def _assert_close(output: Any, reference: Any) -> None:
    import torch

    torch.testing.assert_close(output.float(), reference, atol=0.003, rtol=0.003)


def _input_buffers(torch: Any, sizes: tuple[int, ...]) -> dict[int, tuple[Any, Any, Any]]:
    return {
        size: tuple(
            torch.empty(
                (1, HEADS, size, HEAD_DIM),
                device="cuda",
                dtype=torch.float16,
            )
            for _ in range(3)
        )
        for size in sizes
    }


def _fill_inputs(
    buffers: tuple[Any, Any, Any], generator: Any
) -> None:
    for tensor in buffers:
        tensor.normal_(generator=generator)


def _capture_graphs(
    torch: Any,
    sdpa: Any,
    sdp_backend: Any,
    cache_shapes: tuple[int, ...],
    buffers: dict[int, tuple[Any, Any, Any]],
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    graphs: dict[int, dict[str, Any]] = {}
    torch.cuda.synchronize()
    baseline_allocated = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for size in cache_shapes:
        static_qkv = tuple(torch.empty_like(tensor) for tensor in buffers[size])
        generator = torch.Generator(device="cuda").manual_seed(910_000 + size)
        _fill_inputs(static_qkv, generator)
        with torch.nn.attention.sdpa_kernel(sdp_backend.FLASH_ATTENTION):
            for _ in range(WARMUP_ITERS):
                sdpa(*static_qkv, is_causal=True)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = sdpa(*static_qkv, is_causal=True)
        graph.replay()
        torch.cuda.synchronize()
        graphs[size] = {
            "graph": graph,
            "static_qkv": static_qkv,
            "output": output,
        }
    elapsed = time.perf_counter() - start
    capture_stats = {
        "capture_wall_s": elapsed,
        "captured_shapes": list(cache_shapes),
        "capture_count": len(cache_shapes),
        "memory_allocated_before_bytes": baseline_allocated,
        "memory_allocated_after_bytes": torch.cuda.memory_allocated(),
        "peak_allocated_since_reset_bytes": torch.cuda.max_memory_allocated(),
        "cache_memory_delta_bytes": torch.cuda.memory_allocated() - baseline_allocated,
    }
    return graphs, capture_stats


def _preflight(
    torch: Any,
    sdpa: Any,
    buffers: dict[int, tuple[Any, Any, Any]],
    graphs: dict[int, dict[str, Any]],
    seed: int,
) -> list[dict[str, Any]]:
    rows = []
    for size in TRACE_SHAPES:
        inputs = buffers[size]
        generator = torch.Generator(device="cuda").manual_seed(seed + size)
        _fill_inputs(inputs, generator)
        torch.cuda.synchronize()
        reference = _reference(inputs)
        with torch.nn.attention.sdpa_kernel(
            torch.nn.attention.SDPBackend.FLASH_ATTENTION
        ):
            eager_output = sdpa(*inputs, is_causal=True)
        _assert_close(eager_output, reference)
        route = "graph" if size in graphs else "eager_fallback"
        if size in graphs:
            static_qkv = graphs[size]["static_qkv"]
            for target, source in zip(static_qkv, inputs, strict=True):
                target.copy_(source)
            graphs[size]["graph"].replay()
            _assert_close(graphs[size]["output"], reference)
        torch.cuda.synchronize()
        rows.append({
            "size": size,
            "route": route,
            "eager_reference_parity": True,
            "dispatched_path_parity": True,
            "max_abs_error": float(
                (eager_output.float() - reference).abs().max().item()
            ),
        })
    return rows


def _run_trace(
    torch: Any,
    sdpa: Any,
    buffers: dict[int, tuple[Any, Any, Any]],
    graphs: dict[int, dict[str, Any]],
    trace: tuple[int, ...],
    seed: int,
    *,
    shape_dispatch: bool,
) -> dict[str, Any]:
    generators = {
        size: torch.Generator(device="cuda").manual_seed(seed * 100_003 + size)
        for size in buffers
    }
    start_events = []
    end_events = []
    path_counts = Counter()
    torch.cuda.synchronize()
    wall_start = time.perf_counter()
    for size in trace:
        inputs = buffers[size]
        _fill_inputs(inputs, generators[size])
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        if shape_dispatch and size in graphs:
            entry = graphs[size]
            for target, source in zip(entry["static_qkv"], inputs, strict=True):
                target.copy_(source)
            entry["graph"].replay()
            path_counts["graph_hit"] += 1
        else:
            with torch.nn.attention.sdpa_kernel(
                torch.nn.attention.SDPBackend.FLASH_ATTENTION
            ):
                output = sdpa(*inputs, is_causal=True)
            del output
            path_counts["eager"] += 1
            if shape_dispatch:
                path_counts["eager_fallback"] += 1
        end_event.record()
        start_events.append(start_event)
        end_events.append(end_event)
    torch.cuda.synchronize()
    wall_s = time.perf_counter() - wall_start
    latency_us = [
        float(start.elapsed_time(end) * 1000)
        for start, end in zip(start_events, end_events, strict=True)
    ]
    return {
        "requests": len(trace),
        "path_counts": dict(path_counts),
        "trace_wall_s": wall_s,
        "trace_throughput_rps": len(trace) / wall_s,
        "gpu_service_latency_us": {
            "mean": statistics.mean(latency_us),
            "median": statistics.median(latency_us),
            "p95": sorted(latency_us)[int(0.95 * (len(latency_us) - 1))],
            "samples": latency_us,
        },
    }


def _run_session(
    *,
    queue_id: int,
    seed: int,
    counts: tuple[int, ...],
    cache_shapes: tuple[int, ...],
    output_dir: Path,
) -> dict[str, Any]:
    import torch
    from torch.nn.attention import SDPBackend
    from torch.nn.functional import scaled_dot_product_attention as sdpa

    torch.backends.cuda.matmul.allow_tf32 = False
    trace = make_trace(counts, seed + queue_id * 10_007)
    all_sizes = tuple(sorted(set(TRACE_SHAPES)))
    buffers = _input_buffers(torch, all_sizes)
    # Common eager warmup prevents library initialization from being charged to
    # one dispatch policy. It does not perform graph capture.
    warm_gen = torch.Generator(device="cuda").manual_seed(seed + 777)
    with torch.nn.attention.sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for size in all_sizes:
            for _ in range(WARMUP_ITERS):
                _fill_inputs(buffers[size], warm_gen)
                sdpa(*buffers[size], is_causal=True)
    torch.cuda.synchronize()

    graphs, capture_stats = _capture_graphs(
        torch, sdpa, SDPBackend, cache_shapes, buffers
    )
    correctness = _preflight(torch, sdpa, buffers, graphs, seed + 17)

    order = (
        ("eager", "shape_dispatch")
        if (queue_id + seed) % 2 == 0
        else ("shape_dispatch", "eager")
    )
    arms = {}
    for arm in order:
        arms[arm] = _run_trace(
            torch,
            sdpa,
            buffers,
            graphs,
            trace,
            seed + 100,
            shape_dispatch=arm == "shape_dispatch",
        )

    eager = arms["eager"]
    routed = arms["shape_dispatch"]
    net_wall_s = eager["trace_wall_s"] - (
        routed["trace_wall_s"] + capture_stats["capture_wall_s"]
    )
    result = {
        "queue_id": queue_id,
        "seed": seed,
        "trace_counts_by_shape": {
            str(size): count for size, count in zip(TRACE_SHAPES, counts, strict=True)
        },
        "trace_sha256": hashlib.sha256(
            json.dumps(trace, separators=(",", ":")).encode()
        ).hexdigest(),
        "measurement_order": list(order),
        "capture": capture_stats,
        "correctness": correctness,
        "eager": eager,
        "shape_dispatch": routed,
        "shape_dispatch_net_wall_s_vs_eager": net_wall_s,
        "shape_dispatch_net_wall_s_includes": [
            "capture_wall_s",
            "full_trace_wall_s",
        ],
        "operator": "Flash SDPA; causal; fp16; batch=1; heads=8; head_dim=64",
        "graph_cache_capacity": CAPACITY,
        "correctness_gate_passed": all(item["dispatched_path_parity"] for item in correctness),
    }
    _write_json(output_dir / f"q{queue_id}-s{seed}.json", result)
    return result


def run(output_dir: Path) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment")
    root = Path(__file__).resolve().parents[1]
    _check_source_shape_novelty(root)
    output_dir.mkdir(parents=True, exist_ok=False)
    calibration_cache = choose_cache(CALIBRATION_COUNTS, CAPACITY)
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,uuid,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    protocol = {
        "schema": "routeinfra.cuda-action-shape-dispatch.v1",
        "status": "prospective_mechanism_experiment",
        "gpu": gpu,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "runner_sha256": _sha256(Path(__file__)),
        "operator_fixed": "PyTorch Flash SDPA",
        "action_control": (
            "exact sequence-length graph-cache hit -> copy Q/K/V to static graph "
            "buffers and replay; miss -> eager Flash SDPA"
        ),
        "baseline": "all eager Flash SDPA",
        "calibration_trace_counts": {
            str(size): count for size, count in CALIBRATION_COUNTS.items()
        },
        "graph_cache_capacity": CAPACITY,
        "captured_shapes_selected_from_calibration": list(calibration_cache),
        "evaluation_trace_shapes": list(TRACE_SHAPES),
        "evaluation_trace_counts": [list(row) for row in TRACE_COUNTS],
        "evaluation_seeds": list(SEEDS),
        "requests_per_trace": sum(TRACE_COUNTS[0]),
        "independent_queue_profiles": len(TRACE_COUNTS),
        "same_shape_values_between_calibration_and_evaluation": (
            "intentional operational cache-hit condition; each trace uses fresh "
            "per-request Q/K/V values and distinct input seeds"
        ),
        "timing": (
            "end-to-end trace wall includes per-request Q/K/V buffer generation, "
            "dispatch and synchronization; graph input copies are included. "
            "Graph capture is separately measured and charged once per session."
        ),
        "primary_metric": (
            "eager trace wall - (shape-dispatch trace wall + graph capture wall)"
        ),
        "gpu_service_latency": (
            "CUDA-event time around dispatch; shape-dispatch cache hits include "
            "static-input copies; does not include host-side queueing"
        ),
        "peak_memory": "allocated-memory delta and peak recorded for graph-cache construction",
        "scope_limit": (
            "controlled microbenchmark trace, not a production model-serving trace; "
            "no backend switching and no LLM policy"
        ),
    }
    _write_json(output_dir / "protocol.json", protocol)

    print(
        "Experiment: hold Flash Attention fixed; test whether shape-aware Graph "
        "dispatch with eager fallback pays for its capture cost on mixed traces.",
        flush=True,
    )
    print(
        f"Captured shape set frozen from calibration counts: {calibration_cache}; "
        f"{len(TRACE_COUNTS)} workload profiles x {len(SEEDS)} seeds.",
        flush=True,
    )
    rows = []
    for queue_id, counts in enumerate(TRACE_COUNTS):
        for seed in SEEDS:
            print(f"Measuring queue={queue_id} seed={seed}", flush=True)
            row = _run_session(
                queue_id=queue_id,
                seed=seed,
                counts=counts,
                cache_shapes=calibration_cache,
                output_dir=output_dir,
            )
            rows.append(row)
            print(
                f"  hits={row['shape_dispatch']['path_counts'].get('graph_hit', 0)} "
                f"fallbacks={row['shape_dispatch']['path_counts'].get('eager_fallback', 0)} "
                f"net={row['shape_dispatch_net_wall_s_vs_eager'] * 1000:.3f} ms",
                flush=True,
            )

    by_queue: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_queue.setdefault(row["queue_id"], []).append(row)
    queue_effects = [
        statistics.mean(
            item["shape_dispatch_net_wall_s_vs_eager"] for item in queue_rows
        )
        for queue_rows in by_queue.values()
    ]
    rng = random.Random(20261204)
    bootstrap = sorted(
        statistics.mean(rng.choices(queue_effects, k=len(queue_effects)))
        for _ in range(20_000)
    )
    summary = {
        "schema": "routeinfra.cuda-action-shape-dispatch-summary.v1",
        "status": "prospective_mechanism_experiment",
        "sessions": len(rows),
        "all_correctness_gates_passed": all(
            row["correctness_gate_passed"] for row in rows
        ),
        "graph_hit_requests": sum(
            row["shape_dispatch"]["path_counts"].get("graph_hit", 0)
            for row in rows
        ),
        "eager_fallback_requests": sum(
            row["shape_dispatch"]["path_counts"].get("eager_fallback", 0)
            for row in rows
        ),
        "mean_eager_trace_wall_s": statistics.mean(
            row["eager"]["trace_wall_s"] for row in rows
        ),
        "mean_shape_dispatch_trace_wall_s": statistics.mean(
            row["shape_dispatch"]["trace_wall_s"] for row in rows
        ),
        "mean_graph_capture_wall_s": statistics.mean(
            row["capture"]["capture_wall_s"] for row in rows
        ),
        "mean_shape_dispatch_net_wall_ms": 1000 * statistics.mean(
            row["shape_dispatch_net_wall_s_vs_eager"] for row in rows
        ),
        "median_shape_dispatch_net_wall_ms": 1000 * statistics.median(
            row["shape_dispatch_net_wall_s_vs_eager"] for row in rows
        ),
        "queue_cluster_net_wall_ms": [1000 * value for value in queue_effects],
        "descriptive_queue_bootstrap95_ms": [
            1000 * bootstrap[int(0.025 * len(bootstrap))],
            1000 * bootstrap[int(0.975 * len(bootstrap)) - 1],
        ],
        "shape_dispatch_profitable_sessions": sum(
            row["shape_dispatch_net_wall_s_vs_eager"] > 0 for row in rows
        ),
        "mean_peak_allocated_bytes": statistics.mean(
            row["capture"]["peak_allocated_since_reset_bytes"] for row in rows
        ),
        "mean_cache_memory_delta_bytes": statistics.mean(
            row["capture"]["cache_memory_delta_bytes"] for row in rows
        ),
        "sessions": rows,
        "limitations": [
            "Six queue profiles are the independent workload clusters; seeds are repeated measurements.",
            "Trace is controlled synthetic shape traffic, not a captured production serving trace.",
            "Only exact sequence-length cache hits use CUDA Graph; no padded or bucketed graph reuse.",
            "Net wall value assumes one capture lifecycle per 256-request session; longer-lived workers amortize capture further.",
            "Q/K/V buffer generation is included in trace wall but excluded from CUDA-event operator latency; this is common workload overhead.",
            "No LLM selected the policy; this isolates execution-action value before testing learned policy selection.",
        ],
    }
    _write_json(output_dir / "summary.json", summary)
    print(
        "Summary: "
        f"mean net={summary['mean_shape_dispatch_net_wall_ms']:.3f} ms/session; "
        f"95% queue-bootstrap interval="
        f"{summary['descriptive_queue_bootstrap95_ms'][0]:.3f}.."
        f"{summary['descriptive_queue_bootstrap95_ms'][1]:.3f} ms.",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.output)


if __name__ == "__main__":
    main()
