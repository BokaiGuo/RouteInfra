# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

from routeinfra.research.performance_evolution import (
    AssuranceLane,
    Candidate,
    Diagnosis,
    FunnelPolicy,
    MAPElitesArchive,
    PerformanceEvolution,
    Stage,
    StageStatus,
)
from routeinfra.research.performance_evolution.harness import (
    BaselineProgram,
    CandidateProgram,
    LocalResearchHarness,
    artifact_digest,
)


def write_program(root: Path, *, sleep_seconds: float) -> tuple[str, ...]:
    root.mkdir()
    script = root / "run.py"
    script.write_text(
        "import time\n"
        f"time.sleep({sleep_seconds})\n"
        "print('completed')\n",
        encoding="utf-8",
    )
    return (sys.executable, "/candidate/run.py")


def test_harness_runs_commands_verifiers_and_real_profile_in_one_evaluation(tmp_path):
    candidate_root = tmp_path / "candidate"
    candidate_command = write_program(candidate_root, sleep_seconds=0.01)
    (candidate_root / "proof.smt2").write_text(
        "(declare-const x Int)\n(assert (not (= (+ x 0) x)))\n",
        encoding="utf-8",
    )
    (candidate_root / "module.mlir").write_text("module {}\n", encoding="utf-8")

    baseline_root = tmp_path / "baseline"
    baseline_command = write_program(baseline_root, sleep_seconds=0.05)

    mlir_opt = shutil.which("mlir-opt")
    # The production toolchain is installed in a user cache in the dev image.
    local_mlir_root = Path(
        "/home/gbk/.cache/routeinfra/toolchains/mlir-20/usr/lib/llvm-20"
    )
    if mlir_opt is None and (local_mlir_root / "bin/mlir-opt").exists():
        mlir_opt = str(local_mlir_root / "bin/mlir-opt")
    if not mlir_opt:
        pytest.skip("mlir-opt is not installed")

    z3_python = Path(
        "/home/gbk/.cache/routeinfra/research-venv/bin/python"
    )
    if not z3_python.exists():
        pytest.skip("isolated Z3 Python environment is not installed")

    candidate_hash = artifact_digest(candidate_root)
    program = CandidateProgram(
        artifact_root=candidate_root,
        build_command=(sys.executable, "-c", "print('built')"),
        correctness_command=candidate_command,
        mlir_files=("module.mlir",),
        smt2_files=("proof.smt2",),
        integration_command=candidate_command,
        profile_command=candidate_command,
    )
    baseline = BaselineProgram(
        artifact_root=baseline_root,
        profile_command=baseline_command,
    )
    harness = LocalResearchHarness(
        programs={candidate_hash: program},
        baseline=baseline,
        z3_python=str(z3_python),
        mlir_opt=mlir_opt,
        mlir_library_dirs=(str(local_mlir_root / "lib"),),
        warmups=1,
        repetitions=3,
        lane=AssuranceLane.FORMAL,
    )

    evaluation = harness.evaluate(Candidate("candidate-1", candidate_hash, (0, 0)))

    assert [result.stage for result in evaluation.stage_results] == list(Stage), (
        evaluation.stage_results
    )
    assert all(result.status is StageStatus.PASS for result in evaluation.stage_results)
    assert evaluation.evidence.eligible_for_archive
    assert evaluation.evidence.receipt_id.startswith("routeinfra-evaluation:sha256:")
    assert evaluation.diagnostic_card["stages"][0]["artifact_digest"] == candidate_hash
    symbolic = evaluation.stage_results[2]
    assert symbolic.proof_scope_digest
    assert symbolic.metrics["z3_result"] == "unsat"
    hardware = evaluation.stage_results[3]
    assert hardware.speedup > 1.0
    assert hardware.metrics["profile_samples"] == 3
    assert hardware.metrics["baseline_median_seconds"] > hardware.metrics[
        "candidate_median_seconds"
    ]
    assert hardware.metrics["execution_context_digest"].startswith("sha256:")


def test_harness_rejects_artifact_digest_drift_before_running_candidate(tmp_path):
    candidate_root = tmp_path / "candidate"
    command = write_program(candidate_root, sleep_seconds=0)
    candidate_hash = artifact_digest(candidate_root)
    (candidate_root / "run.py").write_text("raise RuntimeError('must not run')\n")

    baseline_root = tmp_path / "baseline"
    baseline_command = write_program(baseline_root, sleep_seconds=0)
    harness = LocalResearchHarness(
        programs={
            candidate_hash: CandidateProgram(
                artifact_root=candidate_root,
                build_command=command,
                correctness_command=command,
                integration_command=command,
                profile_command=command,
            )
        },
        baseline=BaselineProgram(
            artifact_root=baseline_root,
            profile_command=baseline_command,
        ),
        sandbox_executable=shutil.which("bwrap"),
    )

    evaluation = harness.evaluate(
        Candidate("drifted", candidate_hash, (0,)),
        FunnelPolicy(AssuranceLane.EMPIRICAL),
    )

    assert evaluation.stage_results[0].stage is Stage.BUILD
    assert evaluation.stage_results[0].status is StageStatus.FAIL
    assert "digest" in evaluation.stage_results[0].detail.lower()
    assert not evaluation.evidence.eligible_for_archive


def test_ncu_counter_collection_is_optional_and_does_not_replace_wall_time(tmp_path):
    candidate_root = tmp_path / "candidate"
    command = write_program(candidate_root, sleep_seconds=0)
    digest = artifact_digest(candidate_root)
    baseline_root = tmp_path / "baseline"
    baseline_command = write_program(baseline_root, sleep_seconds=0)
    harness = LocalResearchHarness(
        programs={
            digest: CandidateProgram(
                artifact_root=candidate_root,
                build_command=command,
                correctness_command=command,
                integration_command=command,
                profile_command=command,
            )
        },
        baseline=BaselineProgram(
            artifact_root=baseline_root, profile_command=baseline_command
        ),
        lane=AssuranceLane.EMPIRICAL,
        warmups=0,
        repetitions=1,
        ncu_executable="/not-installed/ncu",
        ncu_metrics=("sm__cycles_elapsed.avg",),
    )

    evaluation = harness.evaluate(Candidate("ncu-optional", digest, (0,)))
    hardware = evaluation.stage_results[3]

    assert evaluation.evidence.eligible_for_archive
    assert hardware.status is StageStatus.PASS
    assert hardware.metrics["hardware_counters_status"] == "unavailable"
    assert hardware.metrics["hardware_counters_tool"] == "ncu"


def test_artifact_digest_is_stable_and_rejects_symlinks(tmp_path):
    root = tmp_path / "artifact"
    root.mkdir()
    (root / "source.c").write_text("int main(void) { return 0; }\n")
    first = artifact_digest(root)
    assert first == artifact_digest(root)

    outside = tmp_path / "outside"
    outside.write_text("secret")
    (root / "escape").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        artifact_digest(root)


def test_registered_candidate_source_is_read_only_inside_execution_sandbox(tmp_path):
    candidate_root = tmp_path / "candidate"
    candidate_root.mkdir()
    source = candidate_root / "source.txt"
    source.write_text("immutable\n")
    baseline_root = tmp_path / "baseline"
    baseline_command = write_program(baseline_root, sleep_seconds=0)
    harness = LocalResearchHarness(
        programs={},
        baseline=BaselineProgram(
            artifact_root=baseline_root,
            profile_command=baseline_command,
        ),
        lane=AssuranceLane.EMPIRICAL,
    )
    digest = harness.register_program(
        CandidateProgram(
            artifact_root=candidate_root,
            build_command=(
                sys.executable,
                "-c",
                "open('/candidate/source.txt', 'w').write('mutated')",
            ),
            correctness_command=baseline_command,
            integration_command=baseline_command,
            profile_command=baseline_command,
        )
    )

    evaluation = harness.evaluate(Candidate("read-only", digest, (0,)))

    assert evaluation.stage_results[0].status is StageStatus.FAIL
    assert source.read_text() == "immutable\n"


def test_built_workspace_executable_can_be_run_by_later_stages(tmp_path):
    candidate_root = tmp_path / "candidate"
    candidate_root.mkdir()
    baseline_root = tmp_path / "baseline"
    baseline_command = write_program(baseline_root, sleep_seconds=0)
    build_script = (
        "from pathlib import Path; import os; "
        "p=Path('/workspace/generated'); "
        "p.write_text('#!/bin/sh\\necho generated\\n'); "
        "p.chmod(0o755)"
    )
    harness = LocalResearchHarness(
        programs={},
        baseline=BaselineProgram(
            artifact_root=baseline_root,
            profile_command=baseline_command,
        ),
        lane=AssuranceLane.EMPIRICAL,
        warmups=0,
        repetitions=1,
    )
    digest = harness.register_program(
        CandidateProgram(
            artifact_root=candidate_root,
            build_command=(sys.executable, "-c", build_script),
            correctness_command=("/workspace/generated",),
            integration_command=("/workspace/generated",),
            profile_command=("/workspace/generated",),
        )
    )

    evaluation = harness.evaluate(Candidate("built-output", digest, (0,)))

    assert evaluation.stage_results[0].status is StageStatus.PASS
    assert evaluation.stage_results[1].status is StageStatus.PASS
    assert evaluation.stage_results[3].status is StageStatus.PASS
    assert evaluation.stage_results[4].status is StageStatus.PASS


def test_sandboxed_harness_runs_a_real_cuda_candidate_when_available(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    if not shutil.which("bwrap") or not shutil.which("prlimit"):
        pytest.skip("bubblewrap and prlimit are required")
    device_nodes = [
        Path(path)
        for path in (
            "/dev/nvidia0",
            "/dev/nvidiactl",
            "/dev/nvidia-uvm",
            "/dev/nvidia-uvm-tools",
            "/dev/nvidia-modeset",
            "/dev/nvidia-caps",
        )
        if Path(path).exists()
    ]
    if not device_nodes:
        pytest.skip("NVIDIA device nodes are unavailable")

    def write_cuda_program(root: Path, repetitions: int) -> tuple[str, ...]:
        root.mkdir()
        (root / "bench.py").write_text(
            "import torch\n"
            "a = torch.ones((512, 512), device='cuda')\n"
            "b = torch.full((512, 512), 2.0, device='cuda')\n"
            f"for _ in range({repetitions}):\n"
            "    out = a @ b\n"
            "torch.cuda.synchronize()\n"
            "assert torch.equal(out, torch.full_like(out, 1024.0))\n"
            "print(torch.cuda.get_device_name(0))\n",
            encoding="utf-8",
        )
        return (sys.executable, "/candidate/bench.py")

    candidate_root = tmp_path / "cuda-candidate"
    candidate_command = write_cuda_program(candidate_root, 2)
    baseline_root = tmp_path / "cuda-baseline"
    baseline_command = write_cuda_program(baseline_root, 4)
    digest = artifact_digest(candidate_root)
    harness = LocalResearchHarness(
        programs={
            digest: CandidateProgram(
                artifact_root=candidate_root,
                build_command=(sys.executable, "-c", "pass"),
                correctness_command=candidate_command,
                integration_command=candidate_command,
                profile_command=candidate_command,
            )
        },
        baseline=BaselineProgram(
            artifact_root=baseline_root,
            profile_command=baseline_command,
        ),
        python_path_mounts=(Path(torch.__file__).parent.parent,),
        device_mounts=device_nodes,
        lane=AssuranceLane.EMPIRICAL,
        warmups=0,
        repetitions=1,
        ncu_metrics=("sm__cycles_elapsed.avg",),
    )

    evaluation = harness.evaluate(Candidate("cuda-smoke", digest, (0,)))

    assert evaluation.evidence.eligible_for_archive, evaluation.stage_results
    profile = evaluation.stage_results[3]
    assert profile.metrics["execution_context_digest"].startswith("sha256:")
    assert "NVIDIA" in profile.metrics["execution_context"]
    assert profile.metrics["hardware_counters_status"] == "unavailable"
    assert profile.metrics["hardware_counters_failure_class"]
    assert profile.metrics["hardware_counters_failure_digests"]


def test_real_harness_is_a_drop_in_evaluator_for_react_search(tmp_path):
    baseline_root = tmp_path / "baseline"
    baseline_command = write_program(baseline_root, sleep_seconds=0.03)
    seed_root = tmp_path / "seed"
    seed_command = write_program(seed_root, sleep_seconds=0.02)
    child_root = tmp_path / "child"
    child_command = write_program(child_root, sleep_seconds=0.005)

    harness = LocalResearchHarness(
        programs={},
        baseline=BaselineProgram(
            artifact_root=baseline_root,
            profile_command=baseline_command,
        ),
        lane=AssuranceLane.EMPIRICAL,
        warmups=0,
        repetitions=1,
    )
    seed_digest = harness.register_program(
        CandidateProgram(
            artifact_root=seed_root,
            build_command=(sys.executable, "-c", "print('seed built')"),
            correctness_command=seed_command,
            integration_command=seed_command,
            profile_command=seed_command,
        )
    )
    child_digest = harness.register_program(
        CandidateProgram(
            artifact_root=child_root,
            build_command=(sys.executable, "-c", "print('child built')"),
            correctness_command=child_command,
            integration_command=child_command,
            profile_command=child_command,
        )
    )

    class Agent:
        def diagnose(self, parent, parent_card, failure_memory):
            return Diagnosis("launch overhead", "reduce candidate runtime")

        def propose(self, parent, diagnosis):
            return Candidate(
                "child", child_digest, (1,), parent_id=parent.candidate_id,
                hypothesis=diagnosis.hypothesis,
            )

    seed = Candidate("seed", seed_digest, (0,))
    seed_evaluation = harness.evaluate(seed)
    loop = PerformanceEvolution(
        archive=MAPElitesArchive(lane=AssuranceLane.EMPIRICAL),
        agent=Agent(),
        evaluator=harness,
    )

    result = loop.run(seed=seed, seed_evaluation=seed_evaluation, budget=1)

    assert result.trials[0].candidate.candidate_id == "child"
    assert result.trials[0].evaluation.evidence.eligible_for_archive
    assert result.trials[0].evaluation.diagnostic_card["stages"][2]["status"] == "not_applicable"
    assert result.trials[0].evaluation.diagnostic_card["stages"][3]["metrics"][
        "profile_samples"
    ] == 1


def test_profiler_does_not_run_when_formal_obligation_fails(tmp_path):
    candidate_root = tmp_path / "candidate"
    command = write_program(candidate_root, sleep_seconds=0)
    (candidate_root / "proof.smt2").write_text(
        "(declare-const x Int)\n(assert (= x 1))\n",
        encoding="utf-8",
    )
    baseline_root = tmp_path / "baseline"
    baseline_command = write_program(baseline_root, sleep_seconds=0)
    z3_python = Path("/home/gbk/.cache/routeinfra/research-venv/bin/python")
    mlir_root = Path(
        "/home/gbk/.cache/routeinfra/toolchains/mlir-20/usr/lib/llvm-20"
    )
    if not z3_python.exists() or not (mlir_root / "bin/mlir-opt").exists():
        pytest.skip("local verifier toolchain is not installed")

    candidate_hash = artifact_digest(candidate_root)
    harness = LocalResearchHarness(
        programs={
            candidate_hash: CandidateProgram(
                artifact_root=candidate_root,
                build_command=command,
                correctness_command=command,
                smt2_files=("proof.smt2",),
                integration_command=command,
                profile_command=command,
            )
        },
        baseline=BaselineProgram(
            artifact_root=baseline_root,
            profile_command=baseline_command,
        ),
        z3_python=str(z3_python),
        mlir_opt=str(mlir_root / "bin/mlir-opt"),
        mlir_library_dirs=(str(mlir_root / "lib"),),
        warmups=0,
        repetitions=1,
    )

    evaluation = harness.evaluate(
        Candidate("invalid-proof", candidate_hash, (0,)),
        FunnelPolicy(AssuranceLane.FORMAL),
    )

    assert [result.stage for result in evaluation.stage_results] == list(Stage)[:3]
    assert evaluation.stage_results[-1].status is StageStatus.FAIL
    assert evaluation.stage_results[-1].counterexample_digest
    assert not evaluation.evidence.measurement_valid
