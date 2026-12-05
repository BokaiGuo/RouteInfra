# SPDX-License-Identifier: Apache-2.0
"""Run a schedule-coupled affine legality and CPU timing experiment.

This is a deterministic transformation sweep, not an LLM-agent trial. The
same schedule manifest renders the C loop nest and configures the affine RAW
legality query. The result proves dependence legality for the declared affine
kernel and measures end-to-end process time; it does not prove C/MLIR semantic
equivalence or provide hardware-counter measurements.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
from pathlib import Path

from routeinfra.research.performance_evolution import (
    AssuranceLane,
    Candidate,
    CandidateProgram,
    LocalResearchHarness,
    artifact_digest,
)
from routeinfra.research.performance_evolution.harness import BaselineProgram
from routeinfra.research.performance_evolution.store import SQLiteResearchStore


Z3_PYTHON = Path("/home/gbk/.cache/routeinfra/research-venv/bin/python")
MLIR_OPT = Path(
    "/home/gbk/.cache/routeinfra/toolchains/mlir-20/usr/lib/llvm-20/bin/mlir-opt"
)
MLIR_ROOT = MLIR_OPT.parents[1]
COMPILER = shutil.which("gcc") or "/usr/bin/gcc"
ROWS = 256
COLS = 256
FIXTURE_SEED = 20261203
SCHEDULES = ((1, 1), (1, 8), (1, 32), (2, 8))


def _kernel_source(tile_i: int, tile_j: int) -> str:
    return f"""#include <stddef.h>
#include <stdint.h>

void kernel(size_t n, int32_t *a) {{
    const size_t row_tiles = (n + {tile_i} - 1) / {tile_i};
    const size_t col_tiles = (n + {tile_j} - 1) / {tile_j};
    for (size_t ti = 0; ti < row_tiles; ++ti) {{
        for (size_t tj = 0; tj < col_tiles; ++tj) {{
            const size_t i_begin = ti * {tile_i};
            const size_t i_end = i_begin + {tile_i} < n ? i_begin + {tile_i} : n;
            const size_t j_begin = tj * {tile_j} + 1;
            const size_t j_limit = (tj + 1) * {tile_j} + 1;
            const size_t j_end = j_limit < n ? j_limit : n;
            for (size_t i = i_begin; i < i_end; ++i) {{
                for (size_t j = j_begin; j < j_end; ++j) {{
                    const int32_t value = a[i * n + j];
                    a[(i + 1) * n + (j - 1)] = value;
                }}
            }}
        }}
    }}
}}
"""


def _baseline_source() -> str:
    return """#include <stddef.h>
#include <stdint.h>

void kernel(size_t n, int32_t *a) {
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 1; j < n; ++j) {
            const int32_t value = a[i * n + j];
            a[(i + 1) * n + (j - 1)] = value;
        }
    }
}
"""


def _mlir_source() -> str:
    return f"""// routeinfra affine schedule domain: i=[0,{ROWS}), j=[1,{COLS})
module {{
  func.func @kernel(%A: memref<{ROWS + 1}x{COLS}xi32>) {{
    affine.for %i = 0 to {ROWS} {{
      affine.for %j = 1 to {COLS} {{
        %v = affine.load %A[%i, %j] : memref<{ROWS + 1}x{COLS}xi32>
        affine.store %v, %A[%i + 1, %j - 1] : memref<{ROWS + 1}x{COLS}xi32>
      }}
    }}
    return
  }}
}}
"""


def _driver_source() -> str:
    return """#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

void kernel(size_t, int32_t *);

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    char *end = NULL;
    unsigned long n = strtoul(argv[1], &end, 10);
    if (!end || *end || n < 2 || n > 2048) return 2;
    uint32_t state = (uint32_t)strtoul(argv[2], NULL, 10);
    size_t count = (size_t)(n + 1) * n;
    int32_t *a = malloc(count * sizeof(*a));
    if (!a) return 3;
    for (size_t k = 0; k < count; ++k) {
        state = 1664525u * state + 1013904223u;
        a[k] = (int32_t)(state >> 8);
    }
    kernel(n, a);
    return fwrite(a, sizeof(*a), count, stdout) != count;
}
"""


def _oracle_source() -> str:
    return """import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

cases = json.loads(Path(__file__).with_name("cases.json").read_text())
group = sys.argv[2]
if group == "profile":
    subprocess.run([sys.argv[1]], check=True, stdout=subprocess.DEVNULL)
    raise SystemExit(0)
repetitions = int(os.environ.get("ROUTEINFRA_PROFILE_BATCH_COUNT", "1")) if group == "bench" else 1
for _ in range(repetitions):
    for n, seed, expected in cases[group]:
        output = subprocess.check_output([sys.argv[1], str(n), str(seed)])
        if hashlib.sha256(output).hexdigest() != expected:
            sys.exit(f"wrong result: n={n}, seed={seed}")
"""


def _benchmark_source() -> str:
    return """#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void kernel(size_t, int32_t *);

enum { N = 256, RUNS = 512 };

int main(void) {
    const size_t count = (size_t)(N + 1) * N;
    int32_t *initial = malloc(count * sizeof(*initial));
    int32_t *working = malloc(count * sizeof(*working));
    if (!initial || !working) return 2;
    uint32_t state = 31;
    for (size_t k = 0; k < count; ++k) {
        state = 1664525u * state + 1013904223u;
        initial[k] = (int32_t)(state >> 8);
    }
    volatile uint64_t checksum = 0;
    for (size_t run = 0; run < RUNS; ++run) {
        memcpy(working, initial, count * sizeof(*working));
        kernel(N, working);
        checksum += (uint32_t)working[(run % N) * N + (run % N)];
    }
    printf("%llu\\n", (unsigned long long)checksum);
    free(working);
    free(initial);
    return 0;
}
"""


def _builder_source() -> str:
    return """import hashlib
import json
from pathlib import Path
import subprocess

candidate = Path("/candidate")
workspace = Path("/workspace")
schedule = json.loads((candidate / "schedule.json").read_text())
kernel = (candidate / "kernel.c").read_bytes()
mlir = (candidate / "module.mlir").read_bytes()
if hashlib.sha256(kernel).hexdigest() != schedule["kernel_source_sha256"]:
    raise SystemExit("kernel source digest does not match schedule manifest")
if hashlib.sha256(mlir).hexdigest() != schedule["mlir_source_sha256"]:
    raise SystemExit("MLIR source digest does not match schedule manifest")
inputs = Path("/opt/routeinfra/input-0")
flags = ["-std=c11", "-O3", "-march=native"]
subprocess.run(
    ["/usr/bin/gcc", *flags, str(candidate / "kernel.c"), str(inputs / "driver.c"),
     "-o", str(workspace / "kernel")],
    check=True,
)
subprocess.run(
    ["/usr/bin/gcc", *flags, str(candidate / "kernel.c"), str(inputs / "benchmark.c"),
     "-o", str(workspace / "bench")],
    check=True,
)
"""


def _compile(source: Path, driver: Path, output: Path) -> None:
    subprocess.run(
        [COMPILER, "-std=c11", "-O3", "-march=native", str(source), str(driver), "-o", str(output)],
        check=True,
        capture_output=True,
        text=True,
    )


def _digest_file(path: Path) -> str:
    return f"sha256:{hashlib.sha256(path.read_bytes()).hexdigest()}"


def _materialize(out: Path) -> tuple[Path, dict[str, dict[str, tuple[int, int]]]]:
    inputs = out / "oracle"
    inputs.mkdir()
    (inputs / "driver.c").write_text(_driver_source())
    (inputs / "oracle.py").write_text(_oracle_source())
    (inputs / "benchmark.c").write_text(_benchmark_source())
    (inputs / "build.py").write_text(_builder_source())
    (inputs / "reference.c").write_text(_baseline_source())
    reference = inputs / "reference"
    _compile(inputs / "reference.c", inputs / "driver.c", reference)
    _compile(inputs / "reference.c", inputs / "benchmark.c", inputs / "reference-bench")

    cases_raw = {
        "check": ((17, 11), (32, 19), (63, 23)),
        "bench": ((ROWS, 31), (ROWS, 37), (ROWS, 43)),
        "integration": ((127, 41), (257, 53)),
    }
    cases: dict[str, list[tuple[int, int, str]]] = {}
    for group, values in cases_raw.items():
        cases[group] = []
        for n, seed in values:
            output = subprocess.check_output([str(reference), str(n), str(seed)])
            expected_size = (n + 1) * n * 4
            if len(output) != expected_size:
                raise RuntimeError(f"reference returned {len(output)} bytes; expected {expected_size}")
            cases[group].append((n, seed, hashlib.sha256(output).hexdigest()))
    (inputs / "cases.json").write_text(json.dumps(cases, sort_keys=True))

    schedule_records: dict[str, dict[str, tuple[int, int]]] = {}
    for tile_i, tile_j in SCHEDULES:
        name = f"tile-{tile_i}x{tile_j}"
        root = out / "candidates" / name
        root.mkdir(parents=True)
        schedule = {
            "schema_version": 1,
            "candidate_id": name,
            "transform": "2d_lexicographic_tiling",
            "tile_sizes": [tile_i, tile_j],
            "loop_order": ["tile_i", "tile_j", "point_i", "point_j"],
            "kernel_domain": {"i": [0, ROWS], "j": [1, COLS]},
            "accesses": {
                "read": ["i", "j"],
                "write": ["i+1", "j-1"],
            },
        }
        kernel = _kernel_source(tile_i, tile_j)
        mlir = _mlir_source()
        schedule["kernel_source_sha256"] = hashlib.sha256(kernel.encode()).hexdigest()
        schedule["mlir_source_sha256"] = hashlib.sha256(mlir.encode()).hexdigest()
        (root / "schedule.json").write_text(json.dumps(schedule, indent=2, sort_keys=True) + "\n")
        (root / "kernel.c").write_text(kernel)
        (root / "module.mlir").write_text(mlir)
        if f"ti * {tile_i}" not in kernel:
            raise RuntimeError("generated C source does not encode declared row tile")
        if f"tj * {tile_j}" not in kernel:
            raise RuntimeError("generated C source does not encode declared column tile")
        schedule_records[name] = {"tile_sizes": (tile_i, tile_j)}
    return inputs, schedule_records


def run(out: Path, *, repetitions: int, seed: int) -> dict[str, object]:
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    inputs, schedules = _materialize(out)
    input_mount = "/opt/routeinfra/input-0"

    def check(executable: str, group: str) -> tuple[str, ...]:
        return (
            "/usr/bin/python3",
            "-I",
            f"{input_mount}/oracle.py",
            executable,
            group,
        )

    baseline = BaselineProgram(inputs, check(f"{input_mount}/reference-bench", "profile"))
    harness = LocalResearchHarness(
        programs={},
        baseline=baseline,
        z3_python=Z3_PYTHON,
        mlir_opt=MLIR_OPT,
        mlir_library_dirs=(MLIR_ROOT / "lib",),
        read_only_mounts=(inputs,),
        warmups=2,
        repetitions=repetitions,
        profile_seed=seed,
        profile_min_duration_seconds=0.25,
        profile_budget_seconds=240,
        lane=AssuranceLane.FORMAL,
    )
    protocol = {
        "experiment": "symbolic-dual-oracle-affine-tiling",
        "protocol_version": 1,
        "claim_scope": {
            "symbolic": "absence of reversed RAW dependence for the restricted affine kernel and declared tiled schedule",
            "hardware": "paired process wall time on the current CPU; each native benchmark process executes 512 reset-and-run iterations at N=256",
            "not_claimed": [
                "whole-program C/MLIR equivalence proof",
                "hardware-counter profile",
                "LLM-generated improvement",
            ],
        },
        "profiler": "native benchmark process performs 512 reset-and-run iterations at N=256; harness times equal paired process invocations",
        "device": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_affinity": sorted(__import__("os").sched_getaffinity(0)),
        },
        "compiler": subprocess.check_output([COMPILER, "--version"], text=True).splitlines()[0],
        "compiler_flags": ["-std=c11", "-O3", "-march=native"],
        "generator_digest": _digest_file(Path(__file__).resolve()),
        "z3_python": str(Z3_PYTHON),
        "mlir_opt": str(MLIR_OPT),
        "mlir_toolchain_root": str(MLIR_ROOT),
        "oracle_artifact_digest": artifact_digest(inputs),
        "oracle_cases": json.loads((inputs / "cases.json").read_text()),
        "profile_repetitions": repetitions,
        "profile_seed": seed,
        "schedules": {name: dict(value) for name, value in schedules.items()},
        "source_binding": "one tile tuple renders kernel.c and configures the affine RAW query; sandbox build verifies candidate source digests against schedule.json",
    }
    protocol_digest = hashlib.sha256(
        json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    protocol["protocol_digest"] = f"sha256:{protocol_digest}"
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    store = SQLiteResearchStore(out / "receipts.sqlite3")
    store.create_experiment("affine-tiling", manifest_digest=protocol["protocol_digest"])
    store.append_event("affine-tiling", "protocol", protocol)

    results: list[dict[str, object]] = []
    candidate_artifacts: dict[str, str] = {}
    for name, schedule in schedules.items():
        tile_i, tile_j = schedule["tile_sizes"]
        root = out / "candidates" / name
        build = ("/usr/bin/python3", "-I", f"{input_mount}/build.py")
        program = CandidateProgram(
            root,
            build,
            check("/workspace/kernel", "check"),
            mlir_files=("module.mlir",),
            affine_files=("module.mlir",),
            affine_tile_sizes=(tile_i, tile_j),
            integration_command=check("/workspace/kernel", "integration"),
            profile_command=check("/workspace/bench", "profile"),
        )
        digest = harness.register_program(program)
        candidate_artifacts[name] = digest
        candidate = Candidate(
            name,
            digest,
            (tile_i, tile_j),
            hypothesis=f"lexicographic 2D tiling with tile sizes ({tile_i},{tile_j})",
        )
        evaluation = harness.evaluate(candidate)
        store.append_evaluation("affine-tiling", candidate, evaluation)
        symbolic = next(
            (item for item in evaluation.stage_results if item.stage.value == "symbolic"),
            None,
        )
        hardware = next(
            (item for item in evaluation.stage_results if item.stage.value == "hardware"),
            None,
        )
        rows = []
        for result in evaluation.stage_results:
            rows.append(
                {
                    "stage": result.stage.value,
                    "status": result.status.value,
                    "duration_ms": result.duration_ms,
                    "speedup": result.speedup,
                    "proof_scope_digest": result.proof_scope_digest,
                    "counterexample_digest": result.counterexample_digest,
                    "metrics": dict(result.metrics),
                    "detail": result.detail,
                }
            )
        results.append(
            {
                "candidate_id": name,
                "artifact_digest": digest,
                "tile_sizes": [tile_i, tile_j],
                "receipt_id": evaluation.evidence.receipt_id,
                "stages": rows,
                "eligible_for_archive": evaluation.evidence.eligible_for_archive,
                "speedup": evaluation.evidence.speedup if evaluation.evidence.measurement_valid else None,
                "symbolic_oracle": (
                    {
                        "status": symbolic.status.value,
                        "proof_scope_digest": symbolic.proof_scope_digest,
                        "counterexample_digest": symbolic.counterexample_digest,
                        "metrics": dict(symbolic.metrics),
                    }
                    if symbolic
                    else None
                ),
                "hardware_oracle": (
                    {
                        "status": hardware.status.value,
                        "speedup": hardware.speedup,
                        "metrics": dict(hardware.metrics),
                    }
                    if hardware
                    else None
                ),
            }
        )

    report: dict[str, object] = {
        "protocol_digest": protocol["protocol_digest"],
        "oracle_artifact_digest": protocol["oracle_artifact_digest"],
        "candidate_artifacts": candidate_artifacts,
        "candidates": results,
        "claim_scope": protocol["claim_scope"],
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    store.append_event("affine-tiling", "outcome", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new, non-existing output directory")
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()
    if args.repetitions < 10:
        parser.error("--repetitions must be >= 10")
    report = run(args.out, repetitions=args.repetitions, seed=args.seed)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
