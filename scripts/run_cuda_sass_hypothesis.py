# SPDX-License-Identifier: Apache-2.0
"""Test a SASS-derived hypothesis about per-element vector-tail predicates.

This is a hardware-diagnosis intervention, not an LLM optimization result.
It compares scalar work distribution, the existing masked width-4 form, and
a width-4 full-vector fast path with a scalar tail. All outcomes are bound to
the exact generated CUDA source and binaries.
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

__global__ void scalar_kernel(const uint32_t* input, uint32_t* output, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = input[i] * 3u + 1u;
}

__global__ void masked_vector_kernel(
    const uint32_t* input, uint32_t* output, int n
) {
    const int base = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
        const int i = base + lane;
        if (i < n) output[i] = input[i] * 3u + 1u;
    }
}

__global__ void split_tail_kernel(
    const uint32_t* input, uint32_t* output, int n
) {
    const int base = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (base + 4 <= n) {
        output[base + 0] = input[base + 0] * 3u + 1u;
        output[base + 1] = input[base + 1] * 3u + 1u;
        output[base + 2] = input[base + 2] * 3u + 1u;
        output[base + 3] = input[base + 3] * 3u + 1u;
    } else {
#pragma unroll
        for (int lane = 0; lane < 4; ++lane) {
            const int i = base + lane;
            if (i < n) output[i] = input[i] * 3u + 1u;
        }
    }
}

static void check(cudaError_t result, const char* where) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", where, cudaGetErrorString(result));
        std::exit(90);
    }
}

using Kernel = void (*)(const uint32_t*, uint32_t*, int);
static Kernel select_kernel(const char* name) {
    if (std::string(name) == "scalar") return scalar_kernel;
    if (std::string(name) == "masked_vector") return masked_vector_kernel;
    if (std::string(name) == "split_tail") return split_tail_kernel;
    return nullptr;
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const char* name = argv[1];
    const int n = std::atoi(argv[2]);
    Kernel kernel = select_kernel(name);
    if (!kernel || n < 1 || n > (1 << 24)) return 2;

    std::vector<uint32_t> host_input(n), host_output(n, 0xdeadbeefu);
    for (int i = 0; i < n; ++i)
        host_input[i] = 1664525u * static_cast<uint32_t>(i) + 1013904223u;
    uint32_t *device_input = nullptr, *device_output = nullptr;
    check(cudaMalloc(&device_input, n * sizeof(uint32_t)), "cudaMalloc input");
    check(cudaMalloc(&device_output, n * sizeof(uint32_t)), "cudaMalloc output");
    check(cudaMemcpy(device_input, host_input.data(), n * sizeof(uint32_t),
                     cudaMemcpyHostToDevice), "copy input");

    const int width = std::string(name) == "scalar" ? 1 : 4;
    const int threads = 128;
    const int blocks = (n + threads * width - 1) / (threads * width);
    kernel<<<blocks, threads>>>(device_input, device_output, n);
    check(cudaGetLastError(), "correctness launch");
    check(cudaDeviceSynchronize(), "correctness synchronize");
    check(cudaMemcpy(host_output.data(), device_output, n * sizeof(uint32_t),
                     cudaMemcpyDeviceToHost), "copy output");
    for (int i = 0; i < n; ++i) {
        const uint32_t expected = host_input[i] * 3u + 1u;
        if (host_output[i] != expected) {
            std::fprintf(stderr,
                         "mismatch variant=%s index=%d expected=%u actual=%u\n",
                         name, i, expected, host_output[i]);
            return 10;
        }
    }

    cudaEvent_t start, stop;
    check(cudaEventCreate(&start), "create start event");
    check(cudaEventCreate(&stop), "create stop event");
    for (int i = 0; i < 20; ++i) kernel<<<blocks, threads>>>(
        device_input, device_output, n
    );
    check(cudaDeviceSynchronize(), "warmup synchronize");
    check(cudaEventRecord(start), "record start");
    constexpr int repetitions = 256;
    for (int i = 0; i < repetitions; ++i) kernel<<<blocks, threads>>>(
        device_input, device_output, n
    );
    check(cudaEventRecord(stop), "record stop");
    check(cudaEventSynchronize(stop), "stop synchronize");
    float elapsed_ms = 0.0f;
    check(cudaEventElapsedTime(&elapsed_ms, start, stop), "elapsed time");
    std::printf("{\"status\":\"pass\",\"variant\":\"%s\",\"n\":%d,"
                "\"time_us\":%.8f,\"repetitions\":%d}\n",
                name, n, elapsed_ms * 1000.0f / repetitions, repetitions);
    cudaEventDestroy(stop);
    cudaEventDestroy(start);
    cudaFree(device_output);
    cudaFree(device_input);
    return 0;
}
"""


VARIANTS = ("scalar", "masked_vector", "split_tail")
SIZES = {
    "search": (1_048_576,),
    "holdout": (1_048_579, 524_287),
    "tail_correctness": (513, 1027),
}


def _run(command: Sequence[str], *, timeout: float = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(command), capture_output=True, text=True, check=False, timeout=timeout
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bootstrap_median_ci(
    ratios: Sequence[float], *, seed: int, samples: int = 20_000
) -> tuple[float, float]:
    if not ratios or any(not math.isfinite(value) or value <= 0 for value in ratios):
        raise ValueError("paired speed ratios must be finite and positive")
    rng = random.Random(seed)
    estimates = sorted(
        statistics.median(ratios[rng.randrange(len(ratios))] for _ in ratios)
        for _ in range(samples)
    )
    return estimates[int(0.025 * samples)], estimates[int(0.975 * samples)]


def _parse_ncu_csv(text: str) -> dict[str, dict[str, str]]:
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
                "value": value,
                "unit": row.get("Metric Unit", ""),
            }
    return result


def run_experiment(
    output: Path,
    *,
    pairs: int = 30,
    seed: int = 20261203,
    ncu_path: Path | None = None,
) -> dict[str, object]:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("nvcc is required")
    source_path = output / "sass_hypothesis.cu"
    source_path.write_text(CUDA_SOURCE, encoding="utf-8")
    binaries = {name: output / name for name in VARIANTS}
    build_receipts: dict[str, object] = {}
    for name, binary in binaries.items():
        command = [
            nvcc, "-O3", "-lineinfo", "-std=c++17", "-arch=sm_120",
            str(source_path), "-o", str(binary),
        ]
        started = time.monotonic()
        result = _run(command, timeout=180)
        build_receipts[name] = {
            "command": command,
            "returncode": result.returncode,
            "seconds": time.monotonic() - started,
            "stdout": result.stdout[-2000:],
            "stderr": result.stderr[-2000:],
            "binary_sha256": _sha256(binary) if result.returncode == 0 else None,
        }
        if result.returncode:
            raise RuntimeError(f"nvcc failed for {name}: {result.stderr[-2000:]}")

    sanitizer = shutil.which("compute-sanitizer")
    sanitizer_receipts: dict[str, object] = {}
    for size in SIZES["tail_correctness"]:
        for name, binary in binaries.items():
            if sanitizer:
                result = _run(
                    [sanitizer, "--tool", "memcheck", str(binary), name, str(size)],
                    timeout=120,
                )
                sanitizer_receipts[f"{name}:{size}"] = {
                    "returncode": result.returncode,
                    "stdout": result.stdout[-2000:],
                    "stderr": result.stderr[-2000:],
                }
                if result.returncode:
                    raise RuntimeError(
                        f"sanitizer/correctness failed for {name}, n={size}"
                    )
            else:
                result = _run([str(binary), name, str(size)], timeout=60)
                sanitizer_receipts[f"{name}:{size}"] = {
                    "available": False,
                    "returncode": result.returncode,
                    "stdout": result.stdout[-2000:],
                    "stderr": result.stderr[-2000:],
                }
                if result.returncode:
                    raise RuntimeError(f"correctness failed for {name}, n={size}")

    rng = random.Random(seed)
    raw: list[dict[str, object]] = []
    for group, sizes in (("search", SIZES["search"]), ("holdout", SIZES["holdout"])):
        for n in sizes:
            for pair_id in range(pairs):
                order = list(VARIANTS)
                rng.shuffle(order)
                samples_for_pair: dict[str, float] = {}
                for order_index, name in enumerate(order):
                    result = _run([str(binaries[name]), name, str(n)], timeout=90)
                    if result.returncode:
                        raise RuntimeError(
                            f"benchmark failed {name}, n={n}: {result.stderr[-1000:]}"
                        )
                    try:
                        record = json.loads(result.stdout.strip().splitlines()[-1])
                        elapsed = float(record["time_us"])
                    except (IndexError, KeyError, ValueError, json.JSONDecodeError) as exc:
                        raise RuntimeError(f"invalid benchmark output: {result.stdout}") from exc
                    samples_for_pair[name] = elapsed
                    raw.append({
                        "group": group,
                        "n": n,
                        "pair_id": pair_id,
                        "order_index": order_index,
                        "variant": name,
                        "time_us": elapsed,
                        "repetitions_per_measurement": 256,
                    })
                for name in VARIANTS:
                    if not math.isfinite(samples_for_pair[name]) or samples_for_pair[name] <= 0:
                        raise RuntimeError("non-positive or non-finite timer result")

    with (output / "timings.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(raw[0]))
        writer.writeheader()
        writer.writerows(raw)

    summaries: dict[str, object] = {}
    for group, sizes in (("search", SIZES["search"]), ("holdout", SIZES["holdout"])):
        for n in sizes:
            subset = [row for row in raw if row["group"] == group and row["n"] == n]
            by_pair: dict[int, dict[str, float]] = {}
            for row in subset:
                by_pair.setdefault(int(row["pair_id"]), {})[
                    str(row["variant"])
                ] = float(row["time_us"])
            result_row: dict[str, object] = {
                "pairs": len(by_pair),
                "median_us": {
                    name: statistics.median(values[name] for values in by_pair.values())
                    for name in VARIANTS
                },
                "comparisons_vs_scalar": {},
            }
            comparisons: dict[str, object] = {}
            for name in ("masked_vector", "split_tail"):
                ratios = [
                    by_pair[pair_id]["scalar"] / by_pair[pair_id][name]
                    for pair_id in sorted(by_pair)
                ]
                ci = _bootstrap_median_ci(ratios, seed=seed + n + len(name))
                comparisons[name] = {
                    "paired_median_speedup": statistics.median(ratios),
                    "bootstrap_95_ci": list(ci),
                    "faster_than_scalar": ci[0] > 1.0,
                    "meets_preregistered_5pct_threshold": ci[0] > 1.05,
                }
            result_row["comparisons_vs_scalar"] = comparisons
            summaries[f"{group}:{n}"] = result_row

    ncu = str(ncu_path) if ncu_path else (
        os.environ.get("ROUTEINFRA_NCU") or shutil.which("ncu")
    )
    ncu_receipt: dict[str, object] = {
        "available": bool(ncu),
        "executable": str(Path(ncu).resolve()) if ncu else None,
        "version": None,
        "profiles": {},
    }
    if ncu:
        ncu_version_result = _run([ncu, "--version"], timeout=30)
        ncu_receipt["version"] = ncu_version_result.stdout.strip()
        for name in VARIANTS:
            csv_path = output / f"ncu-{name}.csv"
            command = [
                ncu, "--csv", "--log-file", str(csv_path), "--set", "basic",
                "--launch-skip", "21", "--launch-count", "1",
                "--target-processes", "all", str(binaries[name]), name,
                str(SIZES["search"][0]),
            ]
            if hasattr(os, "geteuid") and os.geteuid() != 0:
                command[:0] = ["sudo", "-n"]
            result = _run(command, timeout=180)
            text = csv_path.read_text(encoding="utf-8", errors="replace") if csv_path.exists() else ""
            metrics = _parse_ncu_csv(text)
            ncu_receipt["profiles"][name] = {
                "returncode": result.returncode,
                "csv": csv_path.name if metrics else None,
                "metrics": metrics,
                "stderr": result.stderr[-2000:],
                "status": "collected" if result.returncode == 0 and metrics else "failed",
            }

    record: dict[str, object] = {
        "experiment": "routeinfra-cuda-sass-predicate-hypothesis",
        "schema_version": 1,
        "claim_boundary": (
            "tests whether a SASS-derived predicate hypothesis predicts better "
            "performance for this elementwise kernel on this device; it is not "
            "an LLM-feedback study or a general CUDA optimization claim"
        ),
        "hypothesis": {
            "observation": (
                "The prior width-4 SASS contains scalar lane loads/stores and "
                "per-element predicates in the main path."
            ),
            "intervention": (
                "Use an unpredicated four-element body for complete vectors and "
                "reserve bounds predicates for the final partial vector."
            ),
            "falsifier": (
                "The split-tail candidate fails exact tail checks, or its paired "
                "speedup interval does not exceed the scalar baseline."
            ),
        },
        "protocol": {
            "device_time_local_date": "2026-12-03",
            "device": _run([
                "nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ]).stdout.strip(),
            "compiler": _run([nvcc, "--version"]).stdout.strip().splitlines()[-1],
            "host": platform.platform(),
            "pair_order": "randomized among all three variants within each pair",
            "seed": seed,
            "pairs_per_size": pairs,
            "sizes": SIZES,
            "primary_metric": (
                "paired median speedup over scalar with percentile-bootstrap 95% CI"
            ),
            "promotion_threshold": "lower 95% bound > 1.05x",
            "bootstrap": {
                "statistic": "median of paired scalar_latency / candidate_latency",
                "method": "percentile bootstrap over paired ratios",
                "resamples": 20_000,
                "confidence_level": 0.95,
                "seed_rule": "experiment_seed + input_size + variant_name_length",
            },
            "search_policy": (
                "candidate is selected only if eligible and its search-size "
                "median speed beats scalar; otherwise retain scalar"
            ),
            "independent_holdout": (
                "holdout sizes are measured after search sizes and do not select "
                "the candidate"
            ),
        },
        "source_sha256": _sha256(source_path),
        "runner": {
            "path": str(Path(__file__).resolve()),
            "sha256": _sha256(Path(__file__).resolve()),
        },
        "builds": build_receipts,
        "sanitizer_and_correctness": sanitizer_receipts,
        "timing_summary": summaries,
        "timing_rows": len(raw),
        "ncu": ncu_receipt,
    }
    search = summaries[f"search:{SIZES['search'][0]}"]
    comparisons = search["comparisons_vs_scalar"]
    selected = "scalar"
    for name in ("masked_vector", "split_tail"):
        if comparisons[name]["meets_preregistered_5pct_threshold"]:
            selected = name
            break
    record["selection"] = {
        "variant": selected,
        "reason": (
            "candidate met the preregistered lower-bound threshold"
            if selected != "scalar"
            else "no width-4 candidate met the preregistered promotion threshold"
        ),
        "heldout_is_selection_blind": True,
    }
    (output / "experiment.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return record


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pairs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--ncu", type=Path)
    args = parser.parse_args(argv)
    if args.pairs < 5:
        parser.error("--pairs must be at least 5")
    record = run_experiment(
        args.output, pairs=args.pairs, seed=args.seed, ncu_path=args.ncu
    )
    print(json.dumps(record["timing_summary"], indent=2, sort_keys=True))
    print(args.output / "experiment.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
