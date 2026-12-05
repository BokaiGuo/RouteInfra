# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

from routeinfra.research.performance_evolution import (
    AssuranceLane, Candidate, Stage, StageStatus,
)
from routeinfra.research.performance_evolution.harness import (
    BaselineProgram, CandidateProgram, LocalResearchHarness,
)
from routeinfra.research.performance_evolution.affine_dependence import (
    AffineParseError, build_raw_legality_obligation, parse_affine_kernel,
)

SAFE = """module {
  func.func @kernel(%A: memref<5x5xi32>) {
    affine.for %i = 0 to 4 {
      affine.for %j = 1 to 5 {
        %v = affine.load %A[%i, %j] : memref<5x5xi32>
        affine.store %v, %A[%i + 1, %j - 1] : memref<5x5xi32>
      }
    }
    return
  }
}
"""


def test_affine_parser_extracts_loop_domain_and_raw_access():
    kernel = parse_affine_kernel(SAFE)
    assert kernel.loop_vars == ("i", "j")
    assert kernel.upper_bounds == (4, 5)
    assert kernel.lower_bounds == (0, 1)
    assert kernel.read_indices == ({"i": 1}, {"j": 1})
    assert kernel.write_indices == ({"i": 1, "constant": 1}, {"j": 1, "constant": -1})


def test_affine_parser_rejects_unknown_or_non_affine_forms():
    with pytest.raises(AffineParseError, match="exactly two"):
        parse_affine_kernel(SAFE.replace("affine.for %j = 1 to 5 {", ""))
    with pytest.raises(AffineParseError, match="unsupported"):
        parse_affine_kernel(SAFE.replace("%i + 1", "%i * %j"))


def test_affine_parser_accepts_pointwise_update_but_rejects_changed_access():
    pointwise = SAFE.replace(
        "memref<5x5xi32>",
        "memref<4x5xi32>",
    ).replace(
        "affine.for %j = 1 to 5",
        "affine.for %j = 0 to 5",
    ).replace(
        "affine.load %A[%i, %j] : memref<4x5xi32>",
        "affine.load %A[%i, %j] : memref<4x5xi32>",
    ).replace(
        "%v = affine.load %A[%i, %j] : memref<4x5xi32>\n"
        "        affine.store %v, %A[%i + 1, %j - 1] : memref<4x5xi32>",
        "%v = affine.load %A[%i, %j] : memref<4x5xi32>\n"
        "        %next = arith.addi %v, %v : i32\n"
        "        affine.store %next, %A[%i, %j] : memref<4x5xi32>",
    )
    parsed = parse_affine_kernel(pointwise)
    assert parsed.read_indices == parsed.write_indices
    with pytest.raises(AffineParseError, match="identical read/write"):
        parse_affine_kernel(
            pointwise.replace(
                "affine.store %next, %A[%i, %j]",
                "affine.store %next, %A[%i + 1, %j]",
            )
        )


def test_z3_obligation_distinguishes_legal_and_illegal_tiling():
    kernel = parse_affine_kernel(SAFE)
    legal = build_raw_legality_obligation(kernel, tile_sizes=(1, 1))
    illegal = build_raw_legality_obligation(kernel, tile_sizes=(2, 2))
    z3_python = Path("/home/gbk/.cache/routeinfra/research-venv/bin/python")
    if not z3_python.exists():
        pytest.skip("Z3 Python environment is unavailable")
    import subprocess

    def solve(query):
        runner = "import json,sys,z3;s=z3.Solver();s.from_string(sys.stdin.read());r=s.check();print(json.dumps({'r':str(r),'m':s.model().sexpr() if r==z3.sat else ''}))"
        completed = subprocess.run(
            [str(z3_python), "-c", runner], input=query, text=True,
            capture_output=True, check=True,
        )
        return __import__("json").loads(completed.stdout)

    assert solve(legal)["r"] == "unsat"
    assert solve(illegal)["r"] == "sat"


def test_z3_obligation_rejects_reversed_loop_order():
    swapped = SAFE.replace(
        "affine.for %i = 0 to 4 {\n      affine.for %j = 1 to 5 {",
        "affine.for %j = 1 to 5 {\n      affine.for %i = 0 to 4 {",
    )
    kernel = parse_affine_kernel(swapped)
    query = build_raw_legality_obligation(
        kernel,
        tile_sizes=(1, 1),
        original_loop_order=("i", "j"),
    )
    z3_python = Path("/home/gbk/.cache/routeinfra/research-venv/bin/python")
    if not z3_python.exists():
        pytest.skip("Z3 Python environment is unavailable")
    import subprocess

    runner = (
        "import json,sys,z3;s=z3.Solver();s.from_string(sys.stdin.read());"
        "r=s.check();print(json.dumps({'r':str(r),'m':s.model().sexpr() if r==z3.sat else ''}))"
    )
    completed = subprocess.run(
        [str(z3_python), "-c", runner],
        input=query,
        text=True,
        capture_output=True,
        check=True,
    )
    result = __import__("json").loads(completed.stdout)
    assert result["r"] == "sat"
    assert result["m"]


def test_formal_harness_generates_affine_obligation_before_z3(tmp_path):
    z3_python = Path("/home/gbk/.cache/routeinfra/research-venv/bin/python")
    mlir_root = Path("/home/gbk/.cache/routeinfra/toolchains/mlir-20/usr/lib/llvm-20")
    if not z3_python.exists() or not (mlir_root / "bin/mlir-opt").exists():
        pytest.skip("local MLIR/Z3 verification toolchain is unavailable")
    baseline_root = tmp_path / "baseline"
    baseline_root.mkdir()
    (baseline_root / "input").write_text("baseline\n")
    candidate_root = tmp_path / "candidate"
    candidate_root.mkdir()
    (candidate_root / "module.mlir").write_text(SAFE)
    harness = LocalResearchHarness(
        programs={},
        baseline=BaselineProgram(baseline_root, (sys.executable, "-c", "pass")),
        z3_python=z3_python,
        mlir_opt=mlir_root / "bin/mlir-opt",
        mlir_library_dirs=(mlir_root / "lib",),
        lane=AssuranceLane.FORMAL,
    )
    digest = harness.register_program(CandidateProgram(
        artifact_root=candidate_root,
        build_command=(sys.executable, "-c", "pass"),
        correctness_command=(sys.executable, "-c", "pass"),
        mlir_files=("module.mlir",),
        affine_files=("module.mlir",),
        affine_tile_sizes=(1, 1),
        integration_command=(sys.executable, "-c", "pass"),
    ))
    evaluation = harness.evaluate(Candidate("affine-safe", digest, (0,)))
    symbolic = next(item for item in evaluation.stage_results if item.stage is Stage.SYMBOLIC)
    assert symbolic.status is StageStatus.PASS, symbolic
    assert symbolic.metrics["affine_raw_result"] == "unsat"

    # The exact same source under a different schedule produces a Z3 model.
    candidate_root2 = tmp_path / "candidate-illegal"
    shutil.copytree(candidate_root, candidate_root2)
    illegal_harness = LocalResearchHarness(
        programs={},
        baseline=BaselineProgram(baseline_root, (sys.executable, "-c", "pass")),
        z3_python=z3_python,
        mlir_opt=mlir_root / "bin/mlir-opt",
        mlir_library_dirs=(mlir_root / "lib",),
        lane=AssuranceLane.FORMAL,
    )
    illegal_digest = illegal_harness.register_program(CandidateProgram(
        artifact_root=candidate_root2,
        build_command=(sys.executable, "-c", "pass"),
        correctness_command=(sys.executable, "-c", "pass"),
        mlir_files=("module.mlir",),
        affine_files=("module.mlir",),
        affine_tile_sizes=(2, 2),
        integration_command=(sys.executable, "-c", "pass"),
    ))
    illegal_eval = illegal_harness.evaluate(Candidate("affine-illegal", illegal_digest, (0,)))
    illegal_symbolic = next(
        item for item in illegal_eval.stage_results if item.stage is Stage.SYMBOLIC
    )
    assert illegal_symbolic.status is StageStatus.FAIL, illegal_symbolic
    assert illegal_symbolic.counterexample_digest
