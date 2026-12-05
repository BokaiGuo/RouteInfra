# SPDX-License-Identifier: Apache-2.0
"""Factorial GPU experiment for per-thread work and block-size mapping.

This is a hardware characterization control, not an LLM search result. It
holds the operation, source, timing protocol, and correctness contract fixed
while varying items processed per thread and CUDA block size.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import random
import shutil
import statistics
import subprocess
import time
from pathlib import Path
from typing import Sequence


CUDA_SOURCE = r"""
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

template<int ITEMS>
__global__ void transform_kernel(
    const uint32_t* input, uint32_t* output, int n
) {
    const int base =
        (blockIdx.x * blockDim.x + threadIdx.x) * ITEMS;
#pragma unroll
    for (int lane = 0; lane < ITEMS; ++lane) {
        const int index = base + lane;
        if (index < n)
            output[index] = input[index] * 3u + 1u;
    }
}

static void check(cudaError_t result, const char* where) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", where, cudaGetErrorString(result));
        std::exit(90);
    }
}

template<int ITEMS>
static void launch(
    const uint32_t* input, uint32_t* output, int n, int threads
) {
    const int blocks = (n + threads * ITEMS - 1) / (threads * ITEMS);
    transform_kernel<ITEMS><<<blocks, threads>>>(input, output, n);
}

static bool run(
    int items, int threads, int n, uint32_t* input, uint32_t* output
) {
    switch (items) {
        case 1: launch<1>(input, output, n, threads); return true;
        case 2: launch<2>(input, output, n, threads); return true;
        case 4: launch<4>(input, output, n, threads); return true;
        case 8: launch<8>(input, output, n, threads); return true;
        default: return false;
    }
}

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    const int items = std::atoi(argv[1]);
    const int threads = std::atoi(argv[2]);
    const int n = std::atoi(argv[3]);
    if ((items != 1 && items != 2 && items != 4 && items != 8) ||
        (threads != 64 && threads != 128 && threads != 256) ||
        n < 1 || n > (1 << 24)) return 2;

    std::vector<uint32_t> host_input(n), host_output(n, 0xdeadbeefu);
    for (int i = 0; i < n; ++i)
        host_input[i] = 1664525u * static_cast<uint32_t>(i) + 1013904223u;
    uint32_t *device_input = nullptr, *device_output = nullptr;
    check(cudaMalloc(&device_input, n * sizeof(uint32_t)), "cudaMalloc input");
    check(cudaMalloc(&device_output, n * sizeof(uint32_t)), "cudaMalloc output");
    check(cudaMemcpy(device_input, host_input.data(), n * sizeof(uint32_t),
                     cudaMemcpyHostToDevice), "copy input");

    if (!run(items, threads, n, device_input, device_output)) return 2;
    check(cudaGetLastError(), "correctness launch");
    check(cudaDeviceSynchronize(), "correctness synchronize");
    check(cudaMemcpy(host_output.data(), device_output, n * sizeof(uint32_t),
                     cudaMemcpyDeviceToHost), "copy output");
    for (int i = 0; i < n; ++i) {
        const uint32_t expected = host_input[i] * 3u + 1u;
        if (host_output[i] != expected) {
            std::fprintf(stderr,
                         "mismatch items=%d threads=%d index=%d "
                         "expected=%u actual=%u\n",
                         items, threads, i, expected, host_output[i]);
            return 10;
        }
    }

    cudaEvent_t start, stop;
    check(cudaEventCreate(&start), "create start event");
    check(cudaEventCreate(&stop), "create stop event");
    for (int i = 0; i < 20; ++i)
        run(items, threads, n, device_input, device_output);
    check(cudaDeviceSynchronize(), "warmup synchronize");
    check(cudaEventRecord(start), "record start");
    constexpr int repetitions = 256;
    for (int i = 0; i < repetitions; ++i)
        run(items, threads, n, device_input, device_output);
    check(cudaEventRecord(stop), "record stop");
    check(cudaEventSynchronize(stop), "stop synchronize");
    float elapsed_ms = 0.0f;
    check(cudaEventElapsedTime(&elapsed_ms, start, stop), "elapsed time");
    std::printf(
        "{\"status\":\"pass\",\"items_per_thread\":%d,"
        "\"threads_per_block\":%d,\"n\":%d,\"time_us\":%.8f,"
        "\"repetitions\":%d}\n",
        items, threads, n, elapsed_ms * 1000.0f / repetitions, repetitions
    );
    cudaEventDestroy(stop);
    cudaEventDestroy(start);
    cudaFree(device_output);
    cudaFree(device_input);
    return 0;
}
"""


ITEMS_PER_THREAD = (1, 2, 4, 8)
THREADS_PER_BLOCK = (64, 128, 256)
CONFIGS = tuple(
    (items, threads)
    for threads in THREADS_PER_BLOCK
    for items in ITEMS_PER_THREAD
)
SIZES = {"search": (1_048_576,), "holdout": (1_048_579, 524_287)}
TAIL_SIZE = 513


def _run(command: Sequence[str], *, timeout: float = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(command), capture_output=True, text=True, check=False, timeout=timeout
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bootstrap_median_ci(
    values: Sequence[float], *, seed: int, samples: int = 20_000
) -> tuple[float, float]:
    if not values or any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("bootstrap values must be finite and positive")
    rng = random.Random(seed)
    estimates = sorted(
        statistics.median(values[rng.randrange(len(values))] for _ in values)
        for _ in range(samples)
    )
    return estimates[int(0.025 * samples)], estimates[int(0.975 * samples)]


def _config_label(config: tuple[int, int]) -> str:
    return f"items{config[0]}_threads{config[1]}"


def _ncu_metrics(text: str) -> dict[str, dict[str, str]]:
    lines = text.splitlines()
    header = next(
        (
            i for i, line in enumerate(lines)
            if line.startswith('"ID"') and '"Section Name"' in line
            and '"Metric Name"' in line
        ),
        None,
    )
    if header is None:
        return {}
    result: dict[str, dict[str, str]] = {}
    for row in csv.DictReader(io.StringIO("\n".join(lines[header:]))):
        name, value = row.get("Metric Name", ""), row.get("Metric Value", "")
        if name and value:
            result[name] = {
                "section": row.get("Section Name", ""),
                "unit": row.get("Metric Unit", ""),
                "value": value,
            }
    return result


def run_experiment(
    output: Path,
    *,
    pairs: int = 20,
    seed: int = 20261203,
    ncu_path: Path | None = None,
) -> dict[str, object]:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("nvcc is required")
    source = output / "mapping_factorial.cu"
    binary = output / "mapping_factorial"
    source.write_text(CUDA_SOURCE, encoding="utf-8")
    build_command = [
        nvcc, "-O3", "-lineinfo", "-std=c++17", "-arch=sm_120",
        str(source), "-o", str(binary),
    ]
    build_started = time.monotonic()
    build = _run(build_command, timeout=180)
    build_receipt = {
        "command": build_command,
        "returncode": build.returncode,
        "seconds": time.monotonic() - build_started,
        "stdout": build.stdout[-2000:],
        "stderr": build.stderr[-2000:],
        "binary_sha256": _sha256(binary) if build.returncode == 0 else None,
    }
    if build.returncode:
        raise RuntimeError(f"nvcc failed: {build.stderr[-2000:]}")

    sanitizer = shutil.which("compute-sanitizer")
    sanitizer_receipts: dict[str, object] = {}
    for items, threads in CONFIGS:
        label = _config_label((items, threads))
        if sanitizer:
            result = _run(
                [
                    sanitizer, "--tool", "memcheck", str(binary),
                    str(items), str(threads), str(TAIL_SIZE),
                ],
                timeout=120,
            )
            sanitizer_receipts[label] = {
                "returncode": result.returncode,
                "stdout": result.stdout[-1500:],
                "stderr": result.stderr[-1500:],
            }
            if result.returncode:
                raise RuntimeError(f"tail sanitizer failed for {label}")
        else:
            result = _run(
                [str(binary), str(items), str(threads), str(TAIL_SIZE)],
                timeout=60,
            )
            sanitizer_receipts[label] = {
                "available": False,
                "returncode": result.returncode,
                "stdout": result.stdout[-1500:],
                "stderr": result.stderr[-1500:],
            }
            if result.returncode:
                raise RuntimeError(f"tail correctness failed for {label}")

    rng = random.Random(seed)
    rows: list[dict[str, object]] = []
    for group, sizes in (("search", SIZES["search"]), ("holdout", SIZES["holdout"])):
        for n in sizes:
            for pair_id in range(pairs):
                order = list(CONFIGS)
                rng.shuffle(order)
                for order_index, (items, threads) in enumerate(order):
                    result = _run(
                        [str(binary), str(items), str(threads), str(n)],
                        timeout=90,
                    )
                    if result.returncode:
                        raise RuntimeError(
                            f"benchmark failed {_config_label((items, threads))}, "
                            f"n={n}: {result.stderr[-1000:]}"
                        )
                    try:
                        measured = json.loads(result.stdout.strip().splitlines()[-1])
                        elapsed = float(measured["time_us"])
                    except (IndexError, KeyError, ValueError, json.JSONDecodeError) as exc:
                        raise RuntimeError(f"invalid benchmark output: {result.stdout}") from exc
                    rows.append({
                        "group": group,
                        "n": n,
                        "pair_id": pair_id,
                        "order_index": order_index,
                        "items_per_thread": items,
                        "threads_per_block": threads,
                        "config": _config_label((items, threads)),
                        "time_us": elapsed,
                        "repetitions_per_measurement": 256,
                    })
    with (output / "timings.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary: dict[str, object] = {}
    by_group_size: dict[tuple[str, int], dict[int, dict[tuple[int, int], float]]] = {}
    for row in rows:
        key = (str(row["group"]), int(row["n"]))
        by_group_size.setdefault(key, {}).setdefault(int(row["pair_id"]), {})[
            (int(row["items_per_thread"]), int(row["threads_per_block"]))
        ] = float(row["time_us"])
    for (group, n), pairs_by_id in by_group_size.items():
        medians = {
            _config_label(config): statistics.median(
                values[config] for values in pairs_by_id.values()
            )
            for config in CONFIGS
        }
        contrasts: dict[str, object] = {}
        for threads in THREADS_PER_BLOCK:
            base = (1, threads)
            for items in ITEMS_PER_THREAD[1:]:
                candidate = (items, threads)
                ratios = [
                    pairs_by_id[pair_id][base] / pairs_by_id[pair_id][candidate]
                    for pair_id in sorted(pairs_by_id)
                ]
                ci = _bootstrap_median_ci(
                    ratios, seed=seed + n + items * 1000 + threads
                )
                contrasts[f"{_config_label(candidate)}_vs_{_config_label(base)}"] = {
                    "paired_median_speedup": statistics.median(ratios),
                    "bootstrap_95_ci": list(ci),
                    "lower_bound_exceeds_1_05": ci[0] > 1.05,
                }
        summary[f"{group}:{n}"] = {
            "pairs": len(pairs_by_id),
            "median_us": medians,
            "within_block_size_width_contrasts": contrasts,
            "fastest_config_by_median": min(medians, key=medians.get),
        }

    search = summary[f"search:{SIZES['search'][0]}"]
    selected_label = search["fastest_config_by_median"]
    selected = next(
        config for config in CONFIGS if _config_label(config) == selected_label
    )

    ncu_executable = str(ncu_path) if ncu_path else (
        os.environ.get("ROUTEINFRA_NCU") or shutil.which("ncu")
    )
    ncu_receipt: dict[str, object] = {
        "available": bool(ncu_executable),
        "executable": str(Path(ncu_executable).resolve()) if ncu_executable else None,
        "version": None,
        "profiles": {},
    }
    if ncu_executable:
        version = _run([ncu_executable, "--version"], timeout=30)
        ncu_receipt["version"] = version.stdout.strip()
        for items, threads in CONFIGS:
            label = _config_label((items, threads))
            csv_path = output / f"ncu-{label}.csv"
            command = [
                ncu_executable, "--csv", "--log-file", str(csv_path),
                "--set", "basic", "--launch-skip", "21", "--launch-count", "1",
                "--target-processes", "all", str(binary), str(items),
                str(threads), str(SIZES["search"][0]),
            ]
            if hasattr(os, "geteuid") and os.geteuid() != 0:
                command[:0] = ["sudo", "-n"]
            result = _run(command, timeout=180)
            text = csv_path.read_text(encoding="utf-8", errors="replace") if csv_path.exists() else ""
            metrics = _ncu_metrics(text)
            ncu_receipt["profiles"][label] = {
                "returncode": result.returncode,
                "csv": csv_path.name if metrics else None,
                "metrics": metrics,
                "stderr": result.stderr[-1500:],
                "status": "collected" if result.returncode == 0 and metrics else "failed",
            }

    device = _run(
        [
            "nvidia-smi", "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ],
        timeout=30,
    )
    record: dict[str, object] = {
        "experiment": "routeinfra-cuda-work-granularity-mapping-factorial",
        "schema_version": 1,
        "claim_boundary": (
            "factorial characterization of items-per-thread and threads-per-block "
            "for one elementwise operation on one GPU; not an LLM search result "
            "or a general CUDA performance claim"
        ),
        "hypothesis": (
            "The width-4 slowdown may arise from work granularity, launch/grid "
            "mapping, or their interaction; the prior tail-predicate intervention "
            "alone did not explain it."
        ),
        "protocol": {
            "device": device.stdout.strip(),
            "compiler": _run([nvcc, "--version"], timeout=30).stdout.strip().splitlines()[-1],
            "host": platform.platform(),
            "date": "2026-12-03",
            "items_per_thread": ITEMS_PER_THREAD,
            "threads_per_block": THREADS_PER_BLOCK,
            "search_size": SIZES["search"][0],
            "holdout_sizes": SIZES["holdout"],
            "tail_correctness_size": TAIL_SIZE,
            "pairs_per_size": pairs,
            "within_pair_order": "randomized across all 12 configurations",
            "measurement": "256 CUDA-event-timed kernel launches per sample",
            "selection": "fastest median configuration on search size only",
            "holdout": "both holdout sizes measured after freezing search selection",
            "timing_gate": (
                "report per-width paired CI against width=1 at the same block size; "
                "candidate promotion requires lower bound > 1.05x"
            ),
            "bootstrap": {
                "statistic": "median paired speed ratio",
                "method": "percentile bootstrap",
                "resamples": 20_000,
                "confidence_level": 0.95,
                "seed_rule": "experiment_seed + n + items_per_thread*1000 + threads_per_block",
            },
        },
        "runner": {
            "path": str(Path(__file__).resolve()),
            "sha256": _sha256(Path(__file__).resolve()),
        },
        "source_sha256": _sha256(source),
        "build": build_receipt,
        "binary_sha256": _sha256(binary),
        "tail_correctness_and_sanitizer": sanitizer_receipts,
        "timing_rows": len(rows),
        "summary": summary,
        "selected_on_search": {
            "items_per_thread": selected[0],
            "threads_per_block": selected[1],
            "config": selected_label,
            "search_median_us": search["median_us"][selected_label],
        },
        "ncu": ncu_receipt,
    }
    (output / "experiment.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return record


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--ncu", type=Path)
    args = parser.parse_args(argv)
    if args.pairs < 5:
        parser.error("--pairs must be at least 5")
    result = run_experiment(
        args.output, pairs=args.pairs, seed=args.seed, ncu_path=args.ncu
    )
    print(json.dumps(result["selected_on_search"], indent=2, sort_keys=True))
    print(args.output / "experiment.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
