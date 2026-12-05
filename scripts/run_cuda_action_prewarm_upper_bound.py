#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Measure the idealized all-shapes-prewarmed Flash Graph policy."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

import run_cuda_action_feedback_trace as trace_exp
import run_cuda_action_trace_boundary as boundary_exp
from run_cuda_action_shape_dispatch import _assert_close, _reference


FAMILIES = (1, 2, 3)  # untouched trace families from the prior frozen protocol
SEEDS = (91009, 91019, 91033)
PAIRS_PER_SHAPE = 128
REUSES_FOR_ACCOUNTING = 100
EXTRA_MEMORY_LIMIT = 16 * 1024**2


def _measure(fn, torch):
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, time.perf_counter() - start


def worker(family, seed):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention as sdpa

    torch.backends.cuda.matmul.allow_tf32 = False
    shapes, _ = boundary_exp.FAMILIES[family]
    generator = torch.Generator(device="cuda").manual_seed(seed + family * 7919)
    inputs = {
        shape: tuple(torch.randn(
            (1, 8, shape, 64), generator=generator,
            device="cuda", dtype=torch.float16,
        ) for _ in range(3))
        for shape in shapes
    }
    references = {shape: _reference(qkv) for shape, qkv in inputs.items()}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs = {}
    static_inputs = {}
    outputs = {}
    capture_s = {}

    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        with torch.cuda.stream(stream):
            for shape, qkv in inputs.items():
                for _ in range(8):
                    warm = sdpa(*qkv, is_causal=True)
                _assert_close(warm, references[shape])
        del warm
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline_allocated = torch.cuda.memory_allocated()

        # Capture every exact shape before the scored trace. Charge capture in
        # the receipt even though it is excluded from request service latency.
        for shape, qkv in inputs.items():
            start = time.perf_counter()
            static = tuple(x.clone() for x in qkv)
            # Clones are produced on the current stream; make their contents
            # visible before capture executes on the dedicated stream.
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = sdpa(*static, is_causal=True)
            # Capturing records work; explicitly execute the graph to materialize
            # its first output before correctness validation and deployment.
            graph.replay()
            torch.cuda.synchronize()
            capture_s[shape] = time.perf_counter() - start
            _assert_close(output, references[shape])
            static_inputs[shape], graphs[shape], outputs[shape] = static, graph, output

        # Verify graph inputs are mutable, not accidentally constant-folded.
        for shape, qkv in inputs.items():
            changed = tuple(-x for x in qkv)
            for target, source in zip(static_inputs[shape], changed, strict=True):
                target.copy_(source)
            graphs[shape].replay()
            _assert_close(outputs[shape], _reference(changed))
            for target, source in zip(static_inputs[shape], qkv, strict=True):
                target.copy_(source)
        torch.cuda.synchronize()

        paired = {shape: {"eager_s": [], "graph_s": []} for shape in shapes}
        order_rng = random.Random(seed * 31 + family)
        for shape in shapes:
            qkv, static, graph, output = (
                inputs[shape], static_inputs[shape], graphs[shape], outputs[shape]
            )

            def eager():
                return sdpa(*qkv, is_causal=True)

            def replay():
                for target, source in zip(static, qkv, strict=True):
                    target.copy_(source)
                graph.replay()
                return output

            # Warm both paths before collecting paired observations.
            for _ in range(8):
                eager_result, _ = _measure(eager, torch)
                replay_result, _ = _measure(replay, torch)
            for _ in range(PAIRS_PER_SHAPE):
                funcs = [("eager_s", eager), ("graph_s", replay)]
                order_rng.shuffle(funcs)
                for key, fn in funcs:
                    result, elapsed = _measure(fn, torch)
                    if key == "eager_s":
                        eager_result = result
                    else:
                        replay_result = result
                    paired[shape][key].append(elapsed)
            # Correctness checks stay outside the latency interval.
            _assert_close(eager_result, references[shape])
            _assert_close(replay_result, references[shape])

    per_shape = {}
    for shape, timings in paired.items():
        eager_median = statistics.median(timings["eager_s"])
        graph_median = statistics.median(timings["graph_s"])
        per_shape[str(shape)] = {
            "eager_median_s": eager_median,
            "graph_median_s": graph_median,
            "paired_savings_s": eager_median - graph_median,
            "eager_samples": timings["eager_s"],
            "graph_samples": timings["graph_s"],
            "capture_s": capture_s[shape],
        }
    max_allocated = torch.cuda.max_memory_allocated() - baseline_allocated
    return {
        "family": family,
        "seed": seed,
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "per_shape": per_shape,
        "capture_total_s": sum(capture_s.values()),
        "capture_by_shape_s": capture_s,
        "extra_peak_allocated_bytes": max_allocated,
        "all_shapes_resident": True,
        "correct": True,
    }


def summarize(rows):
    output = {"cells": {}, "advance": False}
    for family in FAMILIES:
        family_rows = [row for row in rows if row["family"] == family]
        shapes = family_rows[0]["per_shape"]
        cell = {}
        request_savings = []
        total_capture = []
        for shape in shapes:
            savings = [
                row["per_shape"][shape]["paired_savings_s"]
                for row in family_rows
            ]
            capture = [
                row["per_shape"][shape]["capture_s"] for row in family_rows
            ]
            per_request_savings = statistics.median(savings)
            break_even = (
                None if per_request_savings <= 0 else
                math.ceil(statistics.median(capture) / per_request_savings)
            )
            cell[shape] = {
                "median_per_request_savings": per_request_savings,
                "savings_positive_all_seeds": all(x > 0 for x in savings),
                "median_capture_s": statistics.median(capture),
            }
        for row in family_rows:
            request_savings.append(statistics.mean(
                row["per_shape"][shape]["paired_savings_s"] for shape in shapes
            ))
            total_capture.append(row["capture_total_s"])
        mean_saving = statistics.median(request_savings)
        capture_cost = statistics.median(total_capture)
        cell["all_shapes_resident"] = {
            "median_per_request_savings": mean_saving,
            "savings_positive_all_seeds": all(x > 0 for x in request_savings),
            "median_total_capture_s": capture_cost,
            "estimated_break_even_reuses": (
                None if mean_saving <= 0 else math.ceil(capture_cost / mean_saving)
            ),
        }
        output["cells"][str(family)] = cell

    # All four captures are paid together; evaluate their aggregate break-even.
    qualifying = []
    for family in FAMILIES:
        overall = output["cells"][str(family)]["all_shapes_resident"]
        qualifying.append(
            overall["savings_positive_all_seeds"]
            and overall["estimated_break_even_reuses"] is not None
            and overall["estimated_break_even_reuses"] <= REUSES_FOR_ACCOUNTING
        )
    output["advance"] = all(qualifying)
    return output


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    sources = [
        Path(__file__), Path(trace_exp.__file__), Path(boundary_exp.__file__)
    ]
    receipt = {
        "question": "upper bound for capture-before-trace with all exact shapes resident",
        "operator": "FP16 causal Flash SDPA, forced backend",
        "families": FAMILIES,
        "seeds": SEEDS,
        "pairs_per_shape_per_seed": PAIRS_PER_SHAPE,
        "reuses_for_break_even_gate": REUSES_FOR_ACCOUNTING,
        "extra_memory_limit_bytes": EXTRA_MEMORY_LIMIT,
        "accounting": "capture cost charged; no cost conversion for LLM since no LLM used",
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
        },
    }
    (out / "protocol.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    rows = []
    for family in FAMILIES:
        for seed in SEEDS:
            proc = subprocess.run(
                [sys.executable, __file__, "--worker", str(family), str(seed)],
                capture_output=True, text=True, timeout=180, check=False,
            )
            if proc.returncode:
                raise RuntimeError(proc.stderr[-4000:])
            row = json.loads(proc.stdout)
            path = out / f"family-{family}-seed-{seed}.json"
            path.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
            rows.append(row)
            print(f"completed family={family} seed={seed}", flush=True)
    result = summarize(rows)
    result["llm_calls"] = 0
    result["all_correct"] = all(row["correct"] for row in rows)
    result["all_within_memory_limit"] = all(
        row["extra_peak_allocated_bytes"] <= EXTRA_MEMORY_LIMIT for row in rows
    )
    result["advance"] = result["advance"] and result["all_within_memory_limit"]
    (out / "summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", nargs=2, type=int)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(*args.worker)))
    elif args.output:
        run(args.output)
    else:
        parser.error("--output required")
