# SPDX-License-Identifier: Apache-2.0
"""Run a real-GPU positive control for bounded vector-tail falsification.

The intentionally unsafe candidate is a verifier control, never an optimizer
result. The model is not involved in this control, and the result must not be
presented as a CUDA equivalence proof or as evidence for the macro-planning
hypothesis.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path
from typing import Sequence

from routeinfra.research.performance_evolution.hierarchical import (
    append_hardening_case,
    synthesize_adversarial_integer,
)


CUDA_SOURCE = r"""
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifndef VECTOR_WIDTH
#define VECTOR_WIDTH 4
#endif
#ifndef DROP_TAIL
#define DROP_TAIL 0
#endif
#ifndef BENCHMARK
#define BENCHMARK 0
#endif

__global__ void transform(const uint32_t* input, uint32_t* output, int n) {
    const int base = (blockIdx.x * blockDim.x + threadIdx.x) * VECTOR_WIDTH;
#if DROP_TAIL
    if (base + VECTOR_WIDTH > n) return;
#endif
#pragma unroll
    for (int lane = 0; lane < VECTOR_WIDTH; ++lane) {
        const int index = base + lane;
#if !DROP_TAIL
        if (index >= n) continue;
#endif
        output[index] = input[index] * 3u + 1u;
    }
}

static void check(cudaError_t result, const char* where) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", where, cudaGetErrorString(result));
        std::exit(90);
    }
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const int n = std::atoi(argv[1]);
    if (n < 1 || n > (1 << 24)) return 2;
    std::vector<uint32_t> host_input(n), host_output(n, 0xdeadbeefu);
    for (int i = 0; i < n; ++i)
        host_input[i] = 1664525u * static_cast<uint32_t>(i) + 1013904223u;
    uint32_t *device_input = nullptr, *device_output = nullptr;
    check(cudaMalloc(&device_input, n * sizeof(uint32_t)), "cudaMalloc input");
    check(cudaMalloc(&device_output, n * sizeof(uint32_t)), "cudaMalloc output");
    check(cudaMemcpy(device_input, host_input.data(), n * sizeof(uint32_t),
                     cudaMemcpyHostToDevice), "copy input");
    const int threads = 128;
    const int blocks = (n + threads * VECTOR_WIDTH - 1) /
                       (threads * VECTOR_WIDTH);
    transform<<<blocks, threads>>>(device_input, device_output, n);
    check(cudaGetLastError(), "launch");
    check(cudaDeviceSynchronize(), "synchronize");
    check(cudaMemcpy(host_output.data(), device_output, n * sizeof(uint32_t),
                     cudaMemcpyDeviceToHost), "copy output");
    for (int i = 0; i < n; ++i) {
        const uint32_t expected = host_input[i] * 3u + 1u;
        if (host_output[i] != expected) {
            std::fprintf(stderr, "mismatch index=%d expected=%u actual=%u\n",
                         i, expected, host_output[i]);
            return 10;
        }
    }
#if BENCHMARK
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start), "create start event");
    check(cudaEventCreate(&stop), "create stop event");
    for (int i = 0; i < 20; ++i) transform<<<blocks, threads>>>(device_input, device_output, n);
    check(cudaDeviceSynchronize(), "warmup synchronize");
    check(cudaEventRecord(start), "record start");
    constexpr int repetitions = 200;
    for (int i = 0; i < repetitions; ++i)
        transform<<<blocks, threads>>>(device_input, device_output, n);
    check(cudaEventRecord(stop), "record stop");
    check(cudaEventSynchronize(stop), "stop synchronize");
    float elapsed_ms = 0.0f;
    check(cudaEventElapsedTime(&elapsed_ms, start, stop), "elapsed time");
    std::printf("{\"status\":\"pass\",\"n\":%d,\"median_proxy_us\":%.6f,"
                "\"repetitions\":%d}\n", n, elapsed_ms * 1000.0f / repetitions,
                repetitions);
    cudaEventDestroy(stop);
    cudaEventDestroy(start);
#else
    std::printf("{\"status\":\"pass\",\"n\":%d}\n", n);
#endif
    cudaFree(device_output);
    cudaFree(device_input);
    return 0;
}
"""


def _run(command: Sequence[str], *, timeout: float = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(command),
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _build(
    source: Path,
    output: Path,
    *,
    nvcc: str,
    vector_width: int,
    drop_tail: bool,
    benchmark: bool = False,
) -> dict[str, object]:
    command = [
        nvcc,
        "-O3",
        "-lineinfo",
        "-std=c++17",
        "-arch=sm_120",
        f"-DVECTOR_WIDTH={vector_width}",
        f"-DDROP_TAIL={int(drop_tail)}",
        f"-DBENCHMARK={int(benchmark)}",
        str(source),
        "-o",
        str(output),
    ]
    started = time.monotonic()
    result = _run(command, timeout=180)
    return {
        "command": command,
        "duration_seconds": time.monotonic() - started,
        "returncode": result.returncode,
        "stdout": result.stdout[-4000:],
        "stderr": result.stderr[-4000:],
    }


def _execute(binary: Path, n: int) -> dict[str, object]:
    started = time.monotonic()
    result = _run([str(binary), str(n)], timeout=60)
    return {
        "n": n,
        "returncode": result.returncode,
        "duration_seconds": time.monotonic() - started,
        "stdout": result.stdout.strip()[-2000:],
        "stderr": result.stderr.strip()[-2000:],
        "passed": result.returncode == 0,
    }


def run(
    output: Path,
    *,
    z3_python: str | Path | None = None,
    ncu_executable: str | Path | None = None,
) -> dict[str, object]:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    nvcc = shutil.which("nvcc")
    sanitizer = shutil.which("compute-sanitizer")
    if not nvcc:
        raise RuntimeError("nvcc is required for this real-GPU control")
    source = output / "tail_control.cu"
    source.write_text(CUDA_SOURCE, encoding="utf-8")
    action_width = 4
    red_team_case = synthesize_adversarial_integer(
        assumption="multiple_of_width",
        vector_width=action_width,
        minimum=513,
        maximum=4096,
        python_executable=z3_python,
    )
    public_sizes = (256, 512, 1024)
    safe_binary = output / "safe"
    unsafe_binary = output / "unsafe-control"
    scalar_binary = output / "scalar"
    builds = {
        "safe_vector": _build(
            source, safe_binary, nvcc=nvcc, vector_width=action_width,
            drop_tail=False,
        ),
        "unsafe_positive_control": _build(
            source, unsafe_binary, nvcc=nvcc, vector_width=action_width,
            drop_tail=True,
        ),
        "safe_scalar": _build(
            source, scalar_binary, nvcc=nvcc, vector_width=1,
            drop_tail=False,
        ),
    }
    if any(int(item["returncode"]) for item in builds.values()):
        raise RuntimeError("CUDA candidate build failed; inspect build_receipts.json")

    evaluations: dict[str, object] = {}
    for label, binary in (
        ("safe_vector", safe_binary),
        ("unsafe_positive_control", unsafe_binary),
    ):
        evaluations[label] = {
            "public": [_execute(binary, size) for size in public_sizes],
            "red_team": _execute(binary, red_team_case.value),
        }

    sanitizer_receipt: dict[str, object]
    if sanitizer:
        safe_run = _run(
            [sanitizer, "--tool", "memcheck", str(safe_binary), str(red_team_case.value)],
            timeout=120,
        )
        unsafe_run = _run(
            [
                sanitizer, "--tool", "memcheck",
                str(unsafe_binary), str(red_team_case.value),
            ],
            timeout=120,
        )
        sanitizer_receipt = {
            "available": True,
            "safe_returncode": safe_run.returncode,
            "safe_stdout": safe_run.stdout[-4000:],
            "safe_stderr": safe_run.stderr[-4000:],
            "unsafe_returncode": unsafe_run.returncode,
            "unsafe_stdout": unsafe_run.stdout[-4000:],
            "unsafe_stderr": unsafe_run.stderr[-4000:],
            "interpretation": (
                "memcheck checks memory safety only; a missing-write semantic "
                "failure is caught by the independent output comparison"
            ),
        }
    else:
        sanitizer_receipt = {"available": False, "status": "unavailable"}

    benchmark_receipts: dict[str, object] = {}
    for label, width in (("safe_scalar", 1), ("safe_vector", action_width)):
        binary = output / f"{label}-benchmark"
        build = _build(
            source, binary, nvcc=nvcc, vector_width=width,
            drop_tail=False, benchmark=True,
        )
        if build["returncode"] != 0:
            raise RuntimeError(f"benchmark build failed for {label}")
        run_result = _run([str(binary), str(1 << 20)], timeout=120)
        try:
            measurement = json.loads(run_result.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            measurement = {"unparsed_stdout": run_result.stdout[-2000:]}
        benchmark_receipts[label] = {
            "build": build,
            "returncode": run_result.returncode,
            "measurement": measurement,
            "stderr": run_result.stderr[-2000:],
        }

    ncu = str(ncu_executable) if ncu_executable else (
        os.environ.get("ROUTEINFRA_NCU") or shutil.which("ncu")
    )
    ncu_receipt: dict[str, object] = {"available": bool(ncu)}
    if ncu:
        ncu_profiles: dict[str, object] = {}
        for label in ("safe_scalar", "safe_vector"):
            ncu_log = output / f"ncu-{label}.csv"
            benchmark_binary = output / f"{label}-benchmark"
            ncu_command = [
                ncu,
                "--csv",
                "--log-file",
                str(ncu_log),
                "--set",
                "basic",
                "--launch-skip",
                "21",
                "--launch-count",
                "1",
                "--target-processes",
                "all",
                str(benchmark_binary),
                "1048576",
            ]
            if hasattr(os, "geteuid") and os.geteuid() != 0:
                ncu_command.insert(0, "sudo")
                ncu_command.insert(1, "-n")
            ncu_run = _run(ncu_command, timeout=180)
            log_text = (
                ncu_log.read_text(encoding="utf-8", errors="replace")
                if ncu_log.exists()
                else ""
            )
            denied_or_unsupported = any(
                marker in (ncu_run.stderr + log_text)
                for marker in (
                    "ERR_NVGPUCTRPERM",
                    "Profiling is not supported on device",
                    "Skipping unsupported chip",
                )
            )
            metric_rows = _parse_ncu_csv(log_text)
            ncu_profiles[label] = {
                "returncode": ncu_run.returncode,
                "csv_path": ncu_log.name if metric_rows else None,
                "metrics": metric_rows,
                "status": (
                    "collected"
                    if ncu_run.returncode == 0 and metric_rows and not denied_or_unsupported
                    else "permission_or_device_support_failure"
                    if denied_or_unsupported
                    else "collection_failed"
                ),
                "stderr": ncu_run.stderr[-2000:],
            }
        ncu_receipt.update({
            "version": _run([ncu, "--version"]).stdout.strip().splitlines()[-1],
            "profiles": ncu_profiles,
            "status": (
                "collected"
                if all(
                    row["status"] == "collected"
                    for row in ncu_profiles.values()
                )
                else "partial_or_unavailable"
            ),
        })

    hardening_file = output / "hardening-corpus.jsonl"
    redteam_outcome = (
        "counterexample"
        if not evaluations["unsafe_positive_control"]["red_team"]["passed"]
        else "survived"
    )
    append_hardening_case(
        hardening_file,
        red_team_case,
        candidate_digest="sha256:" + hashlib.sha256(
            (source.read_bytes() + b"DROP_TAIL=1").strip()
        ).hexdigest(),
        outcome=redteam_outcome,
        receipt_id=f"cuda-tail-control:{red_team_case.constraint_digest}",
    )
    record: dict[str, object] = {
        "experiment": "routeinfra-cuda-redteam-tail-control",
        "schema_version": 1,
        "claim_boundary": (
            "one real-GPU positive control for an explicitly declared vector-tail "
            "assumption; not an LLM search study, general CUDA verifier, or "
            "source-equivalence proof"
        ),
        "device": {
            "nvidia_smi": _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                "--format=csv,noheader"]).stdout.strip(),
            "cuda_compiler": _run([nvcc, "--version"]).stdout.strip().splitlines()[-1],
            "host": platform.platform(),
        },
        "candidate": {
            "operation": "uint32 y[i] = x[i] * 3 + 1",
            "vector_width": action_width,
            "public_sizes": list(public_sizes),
            "red_team_case": red_team_case.__dict__,
            "safe_candidate_artifact_sha256": hashlib.sha256(
                (source.read_bytes() + b"DROP_TAIL=0").strip()
            ).hexdigest(),
            "unsafe_positive_control_artifact_sha256": hashlib.sha256(
                (source.read_bytes() + b"DROP_TAIL=1").strip()
            ).hexdigest(),
        },
        "builds": builds,
        "correctness": evaluations,
        "compute_sanitizer": sanitizer_receipt,
        "gpu_event_benchmark": benchmark_receipts,
        "ncu": ncu_receipt,
        "result": {
            "safe_survives_public_and_redteam": all(
                row["passed"]
                for row in evaluations["safe_vector"]["public"]
            ) and evaluations["safe_vector"]["red_team"]["passed"],
            "unsafe_control_passes_public": all(
                row["passed"]
                for row in evaluations["unsafe_positive_control"]["public"]
            ),
            "unsafe_control_caught_by_redteam": not evaluations[
                "unsafe_positive_control"
            ]["red_team"]["passed"],
        },
    }
    if not (
        record["result"]["safe_survives_public_and_redteam"]
        and record["result"]["unsafe_control_passes_public"]
        and record["result"]["unsafe_control_caught_by_redteam"]
    ):
        raise RuntimeError("red-team positive-control acceptance criteria failed")
    (output / "experiment.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return record


def _parse_ncu_csv(text: str) -> dict[str, dict[str, str]]:
    """Extract measured section metrics from an NCU CSV log."""
    lines = text.splitlines()
    header = next(
        (
            index for index, line in enumerate(lines)
            if line.startswith('"ID"') and '"Section Name"' in line and '"Metric Name"' in line
        ),
        None,
    )
    if header is None:
        return {}
    metrics: dict[str, dict[str, str]] = {}
    reader = csv.DictReader(io.StringIO("\n".join(lines[header:])))
    for row in reader:
        name = row.get("Metric Name", "")
        value = row.get("Metric Value", "")
        if name and value:
            metrics[name] = {
                "section": row.get("Section Name", ""),
                "value": value,
                "unit": row.get("Metric Unit", ""),
            }
    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--z3-python", type=Path)
    parser.add_argument("--ncu", type=Path)
    args = parser.parse_args(argv)
    result = run(
        args.output,
        z3_python=args.z3_python,
        ncu_executable=args.ncu,
    )
    print(json.dumps(result["result"], indent=2, sort_keys=True))
    print(args.output / "experiment.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
