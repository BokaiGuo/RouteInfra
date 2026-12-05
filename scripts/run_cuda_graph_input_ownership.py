#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""G1 diagnostic: change Q/K/V buffer ownership, not Flash semantics."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys
from time import perf_counter

import run_cuda_action_shape_dispatch as shared

SHAPES = (128, 512, 1024, 2048)
SEEDS = (193, 217, 271)
ARMS = ("eager", "staged", "direct")
PAIRS = 128
HORIZONS = (100, 10_000, 100_000)
MEMORY_LIMIT = 16 * 1024**2


def summarize(rows):
    summary = {}
    for length in SHAPES:
        group = [row for row in rows if row["length"] == length]
        if sorted(row["seed"] for row in group) != sorted(SEEDS):
            raise ValueError(f"incomplete or duplicate seed grid for length {length}")
        summary[length] = {}
        for arm in ARMS[1:]:
            diffs = [
                statistics.median(sample["eager"] - sample[arm] for sample in row["pairs"])
                for row in group
            ]
            capture = [row["capture_s"] for row in group]
            valid = all(row["correct"] and row[f"{arm}_extra_bytes"] <= MEMORY_LIMIT for row in group)
            summary[length][arm] = {
                "seed_savings_s": diffs,
                "median_saving_s": statistics.median(diffs),
                "median_capture_s": statistics.median(capture),
                "correct_and_memory_gate": valid,
                "break_even_requests_by_seed": [
                    math.ceil(cost / saving) if saving > 0 else None
                    for cost, saving in zip(capture, diffs, strict=True)
                ],
                "median_projected_net_s": {
                    n: statistics.median(n * saving - cost
                                         for cost, saving in zip(capture, diffs, strict=True))
                    for n in HORIZONS
                },
            }
    return summary


def worker(length, seed):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention as sdpa

    torch.backends.cuda.matmul.allow_tf32 = False
    rng = torch.Generator(device="cuda").manual_seed(seed)
    dims = (1, shared.HEADS, length, shared.HEAD_DIM)
    fixtures = [tuple(torch.randn(dims, device="cuda", dtype=torch.float16, generator=rng)
                      for _ in range(3)) for _ in range(2)]
    refs = [shared._reference(tuple(x + 0.125 for x in source)) for source in fixtures]
    scratch = tuple(torch.empty_like(x) for x in fixtures[0])
    stream = torch.cuda.Stream()
    fence = torch.cuda.synchronize

    def produce(source, destination):
        for x, dst in zip(source, destination, strict=True):
            torch.add(x, 0.125, out=dst)

    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(shared.WARMUP_ITERS):
                produce(fixtures[0], scratch)
                warm = sdpa(*scratch, is_causal=True)
        fence()
        shared._assert_close(warm, refs[0])
        del warm
        fence()

        def invoke(arm, source):
            produce(source, bound if arm == "direct" else scratch)
            if arm == "eager":
                return sdpa(*scratch, is_causal=True)
            if arm == "staged":
                for x, dst in zip(scratch, bound, strict=True):
                    dst.copy_(x)
            graph.replay()
            return captured

        torch.cuda.reset_peak_memory_stats()
        eager_base = torch.cuda.memory_allocated()
        warm = invoke("eager", fixtures[0])
        fence()
        eager_peak = torch.cuda.max_memory_allocated()
        del warm
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        bound = tuple(torch.empty_like(x) for x in scratch)
        produce(fixtures[0], bound)
        fence()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = sdpa(*bound, is_causal=True)
        graph.replay()
        fence()
        capture_s = perf_counter() - start
        capture_peak = torch.cuda.max_memory_allocated()
        shared._assert_close(captured, refs[0])

        peaks = {}
        for arm in ARMS[1:]:
            torch.cuda.reset_peak_memory_stats()
            for _ in range(shared.WARMUP_ITERS):
                invoke(arm, fixtures[0])
                fence()
            peaks[arm] = max(capture_peak, torch.cuda.max_memory_allocated()) - max(
                eager_peak, eager_base
            )

        order_rng = random.Random(seed)
        pairs = []
        for index in range(PAIRS):
            source_id = index % len(fixtures)
            order = order_rng.sample(ARMS, len(ARMS))
            row = {"fixture": source_id, "order": order}
            for arm in order:
                start = perf_counter()
                output = invoke(arm, fixtures[source_id])
                fence()
                row[arm] = perf_counter() - start
                shared._assert_close(output, refs[source_id])
                del output
                fence()  # keep validation outside the next timed interval too
            pairs.append(row)
    return {"length": length, "seed": seed, "capture_s": capture_s, "pairs": pairs,
            "correct": True, **{f"{a}_extra_bytes": b for a, b in peaks.items()},
            "device": torch.cuda.get_device_name(), "torch": torch.__version__,
            "cuda": torch.version.cuda}


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    print("Measuring Flash replay with charged input production and capture.", flush=True)
    shared._write_json(out / "protocol.json", {
        "shapes": SHAPES, "seeds": SEEDS, "pairs": PAIRS, "horizons": HORIZONS,
        "arms": ARMS, "llm_calls": 0, "memory_limit_bytes": MEMORY_LIMIT,
        "stage": "G1 diagnostic; no trace or LLM transition gate",
        "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (Path(__file__), Path(shared.__file__))},
    })
    rows = []
    for length in SHAPES:
        for seed in SEEDS:
            path = out / f"length-{length}-seed-{seed}.json"
            try:
                proc = subprocess.run(
                    [sys.executable, __file__, "--worker", str(length), str(seed)],
                    capture_output=True, text=True, timeout=120, check=True,
                )
                row = json.loads(proc.stdout)
            except (subprocess.SubprocessError, ValueError) as error:
                shared._write_json(path, {"error": str(error), "stderr": (
                    error.stderr[-4000:] if isinstance(error, subprocess.CalledProcessError) else ""
                )})
                raise
            shared._write_json(path, row)
            rows.append(row)
            print(f"completed length={length} seed={seed}", flush=True)
    shared._write_json(out / "summary.json", summarize(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path)
    group.add_argument("--worker", nargs=2, type=int)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(*args.worker)))
    else:
        run(args.output)
