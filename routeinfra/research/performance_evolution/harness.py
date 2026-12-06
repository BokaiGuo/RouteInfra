# SPDX-License-Identifier: Apache-2.0
"""Executable, fail-closed local harness for performance-evolution trials.

Candidate commands run in bubblewrap with networking disabled, a read-only
system view, and a private writable copy of the exact candidate artifact.
Formal checks prove only the supplied SMT-LIB obligations; those obligations
must be produced by a trusted frontend if they are intended to establish
source-level equivalence.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Mapping, Sequence

from .archive import Candidate
from .affine_dependence import AffineParseError, build_raw_legality_obligation, parse_affine_kernel
from .contracts import AssuranceLane
from .funnel import EvaluationFunnel, FunnelPolicy, Stage, StageResult, StageStatus
from .search import Evaluation


_Z3_CHECK_SCRIPT = r"""
import hashlib
import json
import sys
import z3

solver = z3.Solver()
solver.set(timeout=int(sys.argv[1]))
solver.from_string(sys.stdin.read())
result = solver.check()
model = solver.model().sexpr() if result == z3.sat else None
print(json.dumps({
    "result": str(result),
    "reason": solver.reason_unknown(),
    "model_digest": hashlib.sha256(model.encode()).hexdigest() if model is not None else None,
    "model_preview": model[:8192] if model is not None else None,
    "model_truncated": bool(model is not None and len(model) > 8192),
    "version": z3.get_version_string(),
}))
"""


def artifact_digest(root: str | Path) -> str:
    """Hash a directory tree deterministically; reject links and special files."""
    path = Path(root).resolve(strict=True)
    if not path.is_dir():
        raise ValueError(f"artifact root is not a directory: {path}")
    digest = hashlib.sha256()
    files = sorted(path.rglob("*"), key=lambda item: item.relative_to(path).as_posix())
    for item in files:
        relative = item.relative_to(path).as_posix()
        if item.is_symlink():
            raise ValueError(f"artifact contains a symlink: {relative}")
        if item.is_dir():
            continue
        if not item.is_file():
            raise ValueError(f"artifact contains a special file: {relative}")
        name = relative.encode("utf-8")
        content_hasher = hashlib.sha256()
        with item.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                content_hasher.update(chunk)
        digest.update(len(name).to_bytes(8, "big"))
        digest.update(name)
        digest.update((item.stat().st_mode & 0o777).to_bytes(2, "big"))
        digest.update(content_hasher.digest())
    return f"sha256:{digest.hexdigest()}"


def retain_artifact(root: str | Path, artifact_store: str | Path) -> tuple[str, Path]:
    """Copy an exact artifact tree into a content-addressed persistent store."""
    digest = artifact_digest(root)
    store = Path(artifact_store).resolve()
    store.mkdir(parents=True, exist_ok=True)
    destination = store / digest.removeprefix("sha256:")
    if destination.exists():
        if destination.is_symlink() or artifact_digest(destination) != digest:
            raise ValueError(f"artifact store collision or corruption: {destination}")
        return digest, destination
    shutil.copytree(Path(root), destination)
    if artifact_digest(destination) != digest:
        raise ValueError(f"artifact changed while retaining it: {destination}")
    return digest, destination


def _safe_relative_paths(paths: Sequence[str], field_name: str) -> tuple[str, ...]:
    normalized = tuple(paths)
    for value in normalized:
        path = Path(value)
        if not value or path.is_absolute() or ".." in path.parts:
            raise ValueError(f"{field_name} must contain safe relative paths")
    return normalized


def _command(value: Sequence[str], field_name: str, *, required: bool) -> tuple[str, ...]:
    result = tuple(str(part) for part in value)
    if (required and not result) or any(not part for part in result):
        raise ValueError(f"{field_name} must be a non-empty command")
    return result


@dataclass(frozen=True)
class CandidateProgram:
    """Files and explicit stage commands for one immutable candidate artifact."""

    artifact_root: Path
    build_command: tuple[str, ...]
    correctness_command: tuple[str, ...]
    mlir_files: tuple[str, ...] = ()
    smt2_files: tuple[str, ...] = ()
    affine_files: tuple[str, ...] = ()
    affine_tile_sizes: tuple[int, int] | None = None
    integration_command: tuple[str, ...] = ()
    profile_command: tuple[str, ...] = ()
    timeout_seconds: float = 120.0
    affine_original_loop_order: tuple[str, str] = ("i", "j")

    def __post_init__(self) -> None:
        object.__setattr__(self, "artifact_root", Path(self.artifact_root).resolve())
        object.__setattr__(
            self, "build_command", _command(self.build_command, "build_command", required=True)
        )
        object.__setattr__(
            self,
            "correctness_command",
            _command(self.correctness_command, "correctness_command", required=True),
        )
        object.__setattr__(
            self,
            "integration_command",
            _command(self.integration_command, "integration_command", required=False),
        )
        object.__setattr__(
            self,
            "profile_command",
            _command(self.profile_command, "profile_command", required=False),
        )
        object.__setattr__(self, "mlir_files", _safe_relative_paths(self.mlir_files, "mlir_files"))
        object.__setattr__(self, "smt2_files", _safe_relative_paths(self.smt2_files, "smt2_files"))
        object.__setattr__(
            self, "affine_files", _safe_relative_paths(self.affine_files, "affine_files")
        )
        if self.affine_files:
            if self.affine_tile_sizes is None or len(self.affine_tile_sizes) != 2:
                raise ValueError("affine files require two affine_tile_sizes")
            if any(not isinstance(size, int) or size < 1 for size in self.affine_tile_sizes):
                raise ValueError("affine_tile_sizes must be positive integers")
            if (
                len(self.affine_original_loop_order) != 2
                or set(self.affine_original_loop_order) != {"i", "j"}
            ):
                raise ValueError("affine_original_loop_order must be a permutation of ('i', 'j')")
        elif self.affine_tile_sizes is not None:
            raise ValueError("affine_tile_sizes require affine_files")
        elif self.affine_original_loop_order != ("i", "j"):
            raise ValueError("affine_original_loop_order requires affine_files")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and > 0")


@dataclass(frozen=True)
class BaselineProgram:
    """Trusted baseline artifact and its benchmark command."""

    artifact_root: Path
    profile_command: tuple[str, ...]
    expected_digest: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "artifact_root", Path(self.artifact_root).resolve())
        object.__setattr__(
            self,
            "profile_command",
            _command(self.profile_command, "baseline.profile_command", required=True),
        )


@dataclass(frozen=True)
class _CommandOutcome:
    status: StageStatus
    duration_ms: float
    stdout: str = ""
    stderr: str = ""
    detail: str = ""


class _CandidateContext:
    def __init__(
        self,
        candidate: Candidate,
        program: CandidateProgram | None,
        *,
        baseline: BaselineProgram,
    ) -> None:
        self.candidate = candidate
        self.program = program
        self.baseline = baseline
        self.error: str | None = None
        self.temp = tempfile.TemporaryDirectory(prefix="routeinfra-trial-")
        self.root = Path(self.temp.name)
        self.candidate_root = self.root / "candidate"
        self.baseline_root = self.root / "baseline"
        self.candidate_work = self.root / "candidate-work"
        self.baseline_work = self.root / "baseline-work"
        self.baseline_digest: str | None = None
        if program is None:
            self.error = "no executable program registered for candidate artifact digest"
            return
        try:
            actual_digest = artifact_digest(program.artifact_root)
            if actual_digest != candidate.artifact_digest:
                self.error = (
                    f"candidate artifact digest mismatch: expected "
                    f"{candidate.artifact_digest}, got {actual_digest}"
                )
                return
            shutil.copytree(program.artifact_root, self.candidate_root)
            if artifact_digest(self.candidate_root) != candidate.artifact_digest:
                self.error = "candidate artifact changed while creating isolated workspace"
                return
            self.candidate_work.mkdir()
        except (OSError, ValueError) as exc:
            self.error = f"candidate artifact unavailable: {exc}"

    def close(self) -> None:
        self.temp.cleanup()


class LocalResearchHarness:
    """Connect the actual candidate, dual oracle, profile, and gate stages.

    This local backend requires bubblewrap. If it is absent, executable stages
    return UNSUPPORTED rather than silently running generated code on the host.
    A configured model/data directory can be exposed read-only with
    ``read_only_mounts``; writable candidate state remains confined to the
    temporary workspace.
    """

    def __init__(
        self,
        *,
        programs: Mapping[str, CandidateProgram],
        baseline: BaselineProgram,
        z3_python: str | Path | None = None,
        mlir_opt: str | Path | None = None,
        mlir_library_dirs: Sequence[str | Path] = (),
        sandbox_executable: str | None = None,
        read_only_mounts: Sequence[str | Path] = (),
        python_path_mounts: Sequence[str | Path] = (),
        device_mounts: Sequence[str | Path] = (),
        warmups: int = 1,
        repetitions: int = 5,
        solver_timeout_ms: int = 10_000,
        lane: AssuranceLane = AssuranceLane.FORMAL,
        memory_limit_mb: int | None = 32_768,
        ncu_executable: str | Path | None = None,
        ncu_metrics: Sequence[str] = (),
        profile_seed: int = 0,
        profile_min_duration_seconds: float = 0.5,
        profile_budget_seconds: float | None = None,
    ) -> None:
        if warmups < 0 or repetitions < 1:
            raise ValueError("warmups must be >= 0 and repetitions must be >= 1")
        if solver_timeout_ms < 1:
            raise ValueError("solver_timeout_ms must be >= 1")
        if memory_limit_mb is not None and memory_limit_mb < 1:
            raise ValueError("memory_limit_mb must be >= 1 or None")
        if profile_min_duration_seconds <= 0 or not math.isfinite(
            profile_min_duration_seconds
        ):
            raise ValueError("profile_min_duration_seconds must be finite and > 0")
        if profile_budget_seconds is not None and (
            profile_budget_seconds <= 0 or not math.isfinite(profile_budget_seconds)
        ):
            raise ValueError("profile_budget_seconds must be finite and > 0 or None")
        self.programs = dict(programs)
        self.baseline = baseline
        self.z3_python = str(z3_python) if z3_python else sys.executable
        self.mlir_opt = str(mlir_opt) if mlir_opt else shutil.which("mlir-opt")
        self.mlir_library_dirs = tuple(str(Path(item).resolve()) for item in mlir_library_dirs)
        self.sandbox_executable = (
            sandbox_executable if sandbox_executable is not None else shutil.which("bwrap")
        )
        self.read_only_mounts = tuple(Path(item).resolve() for item in read_only_mounts)
        self.python_path_mounts = tuple(
            Path(item).resolve() for item in python_path_mounts
        )
        self.device_mounts = tuple(Path(item).resolve() for item in device_mounts)
        self.warmups = warmups
        self.repetitions = repetitions
        self.solver_timeout_ms = solver_timeout_ms
        self.lane = lane
        self.memory_limit_mb = memory_limit_mb
        self.ncu_executable = (
            str(ncu_executable) if ncu_executable is not None else None
        )
        self.ncu_metrics = tuple(ncu_metrics)
        if self.ncu_metrics and not self.ncu_executable:
            self.ncu_executable = shutil.which("ncu")
        self.profile_seed = profile_seed
        self.profile_min_duration_seconds = profile_min_duration_seconds
        self.profile_budget_seconds = profile_budget_seconds

    def register_program(self, program: CandidateProgram) -> str:
        """Register a freshly materialized candidate and return its tree digest.

        The command policy remains harness-owned; an agent can supply a new
        source tree without supplying arbitrary stage commands.
        """
        digest = artifact_digest(program.artifact_root)
        self.programs[digest] = program
        return digest

    def evaluate(
        self, candidate: Candidate, policy: FunnelPolicy | None = None
    ) -> Evaluation:
        """Evaluate one candidate and clean its isolated workspace on every exit."""
        effective_policy = policy or FunnelPolicy(self.lane)
        context = _CandidateContext(
            candidate,
            self.programs.get(candidate.artifact_digest),
            baseline=self.baseline,
        )
        try:
            funnel = EvaluationFunnel(
                policy=effective_policy,
                build=_CommandStage(self, context, Stage.BUILD),
                correctness=_CommandStage(self, context, Stage.CORRECTNESS),
                symbolic=_SymbolicVerifier(self, context),
                hardware=_Profiler(self, context),
                integration=_CommandStage(self, context, Stage.INTEGRATION),
            )
            return funnel.evaluate(candidate)
        finally:
            context.close()

    def _run_command(
        self,
        command: Sequence[str],
        workspace: Path,
        artifact_root: Path,
        timeout_seconds: float,
        *,
        extra_mounts: Sequence[tuple[Path, str]] = (),
        library_dirs: Sequence[str] = (),
        input_text: str | None = None,
        extra_env: Mapping[str, str] | None = None,
    ) -> _CommandOutcome:
        if not self.sandbox_executable:
            return _CommandOutcome(
                StageStatus.UNSUPPORTED,
                0.0,
                detail="bubblewrap is required; refusing unsandboxed candidate execution",
            )
        if not command:
            return _CommandOutcome(
                StageStatus.UNSUPPORTED,
                0.0,
                detail="command is empty",
            )
        executable = Path(command[0])
        if executable.is_absolute():
            virtual_mounts = (
                (workspace, Path("/workspace")),
                (artifact_root, Path("/candidate")),
                *extra_mounts,
            )
            mounted_executable = executable
            for source, target in virtual_mounts:
                target_path = Path(target)
                if executable == target_path or target_path in executable.parents:
                    mounted_executable = source / executable.relative_to(target_path)
                    break
            available = mounted_executable.is_file()
        else:
            available = shutil.which(command[0], path="/usr/local/bin:/usr/bin:/bin") is not None
        if not available:
            return _CommandOutcome(
                StageStatus.UNSUPPORTED,
                0.0,
                detail=f"command executable is unavailable: {command[0]}",
            )

        argv = [
            self.sandbox_executable,
            "--unshare-all",
            "--new-session",
            "--die-with-parent",
            "--ro-bind", "/usr", "/usr",
            "--ro-bind", "/lib", "/lib",
            "--ro-bind", "/lib64", "/lib64",
            "--ro-bind", "/bin", "/bin",
            "--ro-bind", "/sbin", "/sbin",
            "--ro-bind", "/etc", "/etc",
            "--proc", "/proc",
            "--dev", "/dev",
            "--tmpfs", "/tmp",
            "--bind", str(workspace), "/workspace",
            "--ro-bind", str(artifact_root), "/candidate",
        ]
        if self.device_mounts:
            argv.extend(("--dir", "/sys", "--ro-bind", "/sys", "/sys"))
            nvidia_proc = Path("/proc/driver/nvidia")
            if nvidia_proc.exists() and any(
                str(device).startswith("/dev/nvidia") for device in self.device_mounts
            ):
                argv.extend(
                    ("--ro-bind", str(nvidia_proc), "/proc/driver/nvidia")
                )
        for index, source in enumerate(self.read_only_mounts):
            if not source.exists():
                return _CommandOutcome(
                    StageStatus.UNSUPPORTED,
                    0.0,
                    detail=f"configured read-only mount does not exist: {source}",
                )
            argv.extend(("--ro-bind", str(source), f"/opt/routeinfra/input-{index}"))
        python_paths: list[str] = []
        for index, source in enumerate(self.python_path_mounts):
            if not source.exists():
                return _CommandOutcome(
                    StageStatus.UNSUPPORTED,
                    0.0,
                    detail=f"configured Python runtime mount does not exist: {source}",
                )
            target = f"/opt/routeinfra/pythonpath-{index}"
            argv.extend(("--ro-bind", str(source), target))
            python_paths.append(target)
        for index, (source, target) in enumerate(extra_mounts):
            if not source.exists():
                return _CommandOutcome(
                    StageStatus.UNSUPPORTED,
                    0.0,
                    detail=f"configured tool mount does not exist: {source}",
                )
            argv.extend(("--ro-bind", str(source), target))
        for device in self.device_mounts:
            if not device.exists():
                return _CommandOutcome(
                    StageStatus.UNSUPPORTED,
                    0.0,
                    detail=f"configured device mount does not exist: {device}",
                )
            argv.extend(("--dev-bind", str(device), str(device)))
        environment = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": "/tmp",
            "TMPDIR": "/tmp",
        }
        if library_dirs:
            environment["LD_LIBRARY_PATH"] = ":".join(library_dirs)
        if python_paths:
            environment["PYTHONPATH"] = ":".join(python_paths)
        argv.extend(("--chdir", "/workspace", "--clearenv"))
        for key, value in environment.items():
            argv.extend(("--setenv", key, value))
        for key, value in (extra_env or {}).items():
            if not key.replace("_", "").isalnum() or not key[0].isalpha():
                return _CommandOutcome(
                    StageStatus.UNSUPPORTED, 0.0, detail=f"invalid environment key: {key}"
                )
            argv.extend(("--setenv", key, value))
        argv.extend(("--", *command))
        limiter = shutil.which("prlimit")
        if not limiter:
            return _CommandOutcome(
                StageStatus.UNSUPPORTED,
                0.0,
                detail="prlimit is required for bounded candidate execution",
            )
        cpu_seconds = max(1, math.ceil(timeout_seconds) + 1)
        limits = [
            f"--cpu={cpu_seconds}",
            "--fsize=67108864",
            "--nofile=256",
        ]
        if self.memory_limit_mb is not None:
            limits.append(f"--as={self.memory_limit_mb * 1024 * 1024}")
        argv = [limiter, *limits, "--", *argv]

        started = time.perf_counter()
        try:
            with tempfile.TemporaryFile() as stdout_file, tempfile.TemporaryFile() as stderr_file:
                completed = subprocess.run(
                    argv,
                    check=False,
                    input=input_text,
                    stdout=stdout_file,
                    stderr=stderr_file,
                    stdin=subprocess.DEVNULL if input_text is None else None,
                    text=input_text is not None,
                    timeout=timeout_seconds,
                    env={},
                    start_new_session=True,
                )
                stdout = _read_tail(stdout_file)
                stderr = _read_tail(stderr_file)
        except subprocess.TimeoutExpired as exc:
            return _CommandOutcome(
                StageStatus.TIMEOUT,
                (time.perf_counter() - started) * 1000,
                detail=f"command exceeded {timeout_seconds:g}s timeout",
                stdout=_decode_output(exc.stdout),
                stderr=_decode_output(exc.stderr),
            )
        except OSError as exc:
            return _CommandOutcome(
                StageStatus.UNKNOWN,
                (time.perf_counter() - started) * 1000,
                detail=f"could not start sandboxed command: {exc}",
            )
        duration_ms = (time.perf_counter() - started) * 1000
        if completed.returncode == 0:
            return _CommandOutcome(StageStatus.PASS, duration_ms, stdout, stderr)
        return _CommandOutcome(
            StageStatus.FAIL,
            duration_ms,
            stdout,
            stderr,
            f"command exited with status {completed.returncode}",
        )


class _CommandStage:
    def __init__(
        self, harness: LocalResearchHarness, context: _CandidateContext, stage: Stage
    ) -> None:
        self.harness = harness
        self.context = context
        self.stage = stage

    def run(self, candidate: Candidate) -> StageResult:
        if self.context.error:
            return StageResult(
                self.stage, StageStatus.FAIL, artifact_digest=candidate.artifact_digest,
                detail=self.context.error,
            )
        assert self.context.program is not None
        command = {
            Stage.BUILD: self.context.program.build_command,
            Stage.CORRECTNESS: self.context.program.correctness_command,
            Stage.INTEGRATION: self.context.program.integration_command,
        }[self.stage]
        if not command:
            return StageResult(
                self.stage, StageStatus.UNSUPPORTED,
                artifact_digest=candidate.artifact_digest,
                detail=f"{self.stage.value} command is not configured",
            )
        outcome = self.harness._run_command(
            command,
            self.context.candidate_work,
            self.context.candidate_root,
            self.context.program.timeout_seconds,
        )
        return StageResult(
            self.stage,
            outcome.status,
            duration_ms=outcome.duration_ms,
            artifact_digest=candidate.artifact_digest,
            detail=_outcome_detail(outcome),
        )


class _SymbolicVerifier:
    def __init__(self, harness: LocalResearchHarness, context: _CandidateContext) -> None:
        self.harness = harness
        self.context = context

    def run(self, candidate: Candidate) -> StageResult:
        if self.context.error:
            return StageResult(
                Stage.SYMBOLIC,
                StageStatus.FAIL,
                artifact_digest=candidate.artifact_digest,
                failure_digest=_digest_text(self.context.error),
                detail=self.context.error,
            )
        program = self.context.program
        assert program is not None
        if not program.smt2_files and not program.affine_files:
            return StageResult(
                Stage.SYMBOLIC,
                StageStatus.UNSUPPORTED,
                artifact_digest=candidate.artifact_digest,
                detail="formal lane requires an SMT-LIB or supported affine obligation",
            )
        if not Path(self.harness.z3_python).is_file():
            return StageResult(
                Stage.SYMBOLIC, StageStatus.UNSUPPORTED,
                artifact_digest=candidate.artifact_digest,
                detail=f"configured Z3 Python interpreter is unavailable: {self.harness.z3_python}",
            )
        z3_command, z3_mounts = _z3_runtime(self.harness.z3_python)
        z3_preflight = self.harness._run_command(
            (*z3_command, "-c", "import z3; print(z3.get_version_string())"),
            self.context.candidate_work,
            self.context.candidate_root,
            min(program.timeout_seconds, 15),
            extra_mounts=z3_mounts,
        )
        if z3_preflight.status is not StageStatus.PASS:
            return StageResult(
                Stage.SYMBOLIC, StageStatus.UNSUPPORTED,
                artifact_digest=candidate.artifact_digest,
                detail=(
                    "sandboxed Z3 preflight failed: "
                    f"{_outcome_detail(z3_preflight)}"
                ),
            )
        z3_version = z3_preflight.stdout.strip().splitlines()[-1]
        mlir_digest_parts: list[bytes] = []
        mlir_version = "not-used"
        started = time.perf_counter()
        if program.mlir_files:
            if not self.harness.mlir_opt:
                return StageResult(
                    Stage.SYMBOLIC, StageStatus.UNSUPPORTED,
                    artifact_digest=candidate.artifact_digest,
                    detail="MLIR files are declared but mlir-opt is unavailable",
                )
            mlir_tool = Path(self.harness.mlir_opt).resolve()
            tool_root = _mlir_tool_root(mlir_tool)
            version_check = self.harness._run_command(
                ("/opt/routeinfra/mlir/bin/mlir-opt", "--version"),
                self.context.candidate_work,
                self.context.candidate_root,
                program.timeout_seconds,
                extra_mounts=((tool_root, "/opt/routeinfra/mlir"),),
                library_dirs=("/opt/routeinfra/mlir/lib", *self.harness.mlir_library_dirs),
            )
            if version_check.status is not StageStatus.PASS:
                return StageResult(
                    Stage.SYMBOLIC,
                    StageStatus.UNSUPPORTED,
                    duration_ms=(time.perf_counter() - started) * 1000,
                    artifact_digest=candidate.artifact_digest,
                    detail=f"MLIR toolchain preflight failed: {_outcome_detail(version_check)}",
                )
            mlir_version = version_check.stdout.strip().splitlines()[0]
            for relative in program.mlir_files:
                source_file = self.context.candidate_root / relative
                if not source_file.is_file():
                    return _symbolic_failure(
                        candidate, f"declared MLIR input is missing: {relative}"
                    )
                mlir_digest_parts.append(source_file.read_bytes())
                virtual_file = Path("/candidate") / relative
                outcome = self.harness._run_command(
                    ("/opt/routeinfra/mlir/bin/mlir-opt", str(virtual_file)),
                    self.context.candidate_work,
                    self.context.candidate_root,
                    program.timeout_seconds,
                    extra_mounts=((tool_root, "/opt/routeinfra/mlir"),),
                    library_dirs=("/opt/routeinfra/mlir/lib", *self.harness.mlir_library_dirs),
                )
                if outcome.status is not StageStatus.PASS:
                    if outcome.status in (StageStatus.TIMEOUT, StageStatus.UNSUPPORTED):
                        return StageResult(
                            Stage.SYMBOLIC,
                            outcome.status,
                            duration_ms=(time.perf_counter() - started) * 1000,
                            artifact_digest=candidate.artifact_digest,
                            detail=_outcome_detail(outcome),
                        )
                    return _symbolic_failure(
                        candidate,
                        _outcome_detail(outcome) or f"mlir-opt rejected {relative}",
                        duration_ms=(time.perf_counter() - started) * 1000,
                    )
        obligation_parts: list[bytes] = []
        obligations: list[tuple[str, bytes, bool]] = []
        for relative in program.smt2_files:
            obligation = self.context.candidate_root / relative
            if not obligation.is_file():
                return _symbolic_failure(
                    candidate, f"declared SMT-LIB obligation is missing: {relative}"
                )
            content = obligation.read_bytes()
            obligation_parts.append(relative.encode() + b"\0" + content)
            obligations.append((relative, content, False))
        affine_files_count = 0
        for relative in program.affine_files:
            source_file = self.context.candidate_root / relative
            if not source_file.is_file():
                return _symbolic_failure(
                    candidate, f"declared affine MLIR input is missing: {relative}"
                )
            try:
                source_text = source_file.read_text(encoding="utf-8")
                kernel = parse_affine_kernel(source_text)
                obligation_text = build_raw_legality_obligation(
                    kernel,
                    tile_sizes=program.affine_tile_sizes,
                    original_loop_order=program.affine_original_loop_order,
                )
            except (OSError, UnicodeDecodeError, AffineParseError, ValueError) as exc:
                return _symbolic_failure(
                    candidate, f"affine dependence extraction failed for {relative}: {exc}"
                )
            generated = obligation_text.encode("utf-8")
            generated_name = f"generated-affine-raw:{relative}"
            obligation_parts.append(generated_name.encode() + b"\0" + generated)
            obligations.append((generated_name, generated, True))
            affine_files_count += 1
        affine_result = "not_run"
        for relative, content, is_affine in obligations:
            solver_command = [
                *z3_command,
                "-c",
                _Z3_CHECK_SCRIPT,
                str(self.harness.solver_timeout_ms),
            ]
            try:
                solver_input = content.decode("utf-8")
            except UnicodeDecodeError:
                return _symbolic_failure(candidate, f"SMT-LIB input is not UTF-8: {relative}")
            checked = self.harness._run_command(
                solver_command,
                self.context.candidate_work,
                self.context.candidate_root,
                self.harness.solver_timeout_ms / 1000 + 5,
                extra_mounts=z3_mounts,
                input_text=solver_input,
            )
            if checked.status is StageStatus.TIMEOUT:
                return StageResult(
                    Stage.SYMBOLIC, StageStatus.TIMEOUT,
                    duration_ms=(time.perf_counter() - started) * 1000,
                    artifact_digest=candidate.artifact_digest,
                    detail=f"Z3 exceeded {self.harness.solver_timeout_ms}ms timeout",
                )
            if checked.status is not StageStatus.PASS:
                if checked.status is StageStatus.FAIL:
                    return _symbolic_failure(
                        candidate,
                        f"Z3 rejected {relative}: {checked.stderr[-4096:]}",
                        duration_ms=(time.perf_counter() - started) * 1000,
                    )
                return StageResult(
                    Stage.SYMBOLIC, checked.status,
                    duration_ms=(time.perf_counter() - started) * 1000,
                    artifact_digest=candidate.artifact_digest,
                    detail=f"sandboxed Z3 execution failed: {_outcome_detail(checked)}",
                )
            try:
                result = json.loads(checked.stdout.strip().splitlines()[-1])
            except (json.JSONDecodeError, IndexError):
                return StageResult(
                    Stage.SYMBOLIC, StageStatus.UNKNOWN,
                    duration_ms=(time.perf_counter() - started) * 1000,
                    artifact_digest=candidate.artifact_digest,
                    detail="Z3 verifier returned an invalid response",
                )
            if result["result"] == "sat":
                if is_affine:
                    affine_result = "sat"
                model_digest = result.get("model_digest") or hashlib.sha256(b"").hexdigest()
                model_preview = result.get("model_preview") or ""
                return StageResult(
                    Stage.SYMBOLIC, StageStatus.FAIL,
                    duration_ms=(time.perf_counter() - started) * 1000,
                    artifact_digest=candidate.artifact_digest,
                    counterexample_digest=f"sha256:{model_digest}",
                    detail=(
                        f"Z3 found a satisfying counterexample for {relative}: "
                        f"{model_preview}"
                    ),
                    metrics={
                        "z3_result": "sat",
                        "affine_raw_result": affine_result,
                        "z3_version": z3_version,
                        "counterexample_truncated": bool(result.get("model_truncated")),
                    },
                )
            if result["result"] != "unsat":
                reason = result.get("reason") or "solver returned unknown"
                status = (
                    StageStatus.TIMEOUT
                    if "timeout" in reason.lower()
                    else StageStatus.UNKNOWN
                )
                return StageResult(
                    Stage.SYMBOLIC, status,
                    duration_ms=(time.perf_counter() - started) * 1000,
                    artifact_digest=candidate.artifact_digest,
                    detail=f"Z3 did not prove {relative}: {reason}",
                    metrics={"z3_result": "unknown", "z3_version": z3_version},
                )
            if is_affine:
                affine_result = "unsat"

        proof_hasher = hashlib.sha256()
        proof_hasher.update(candidate.artifact_digest.encode())
        proof_hasher.update(b"mlir-parse-and-smtlib-unsat-v1\0")
        for part in (*mlir_digest_parts, *obligation_parts):
            proof_hasher.update(len(part).to_bytes(8, "big"))
            proof_hasher.update(part)
        proof_hasher.update(self.harness.z3_python.encode())
        proof_hasher.update(z3_version.encode())
        proof_hasher.update(mlir_version.encode())
        proof_hasher.update((self.harness.mlir_opt or "no-mlir").encode())
        return StageResult(
            Stage.SYMBOLIC,
            StageStatus.PASS,
            duration_ms=(time.perf_counter() - started) * 1000,
            artifact_digest=candidate.artifact_digest,
            proof_scope_digest=f"sha256:{proof_hasher.hexdigest()}",
            detail=(
                "all declared SMT-LIB obligations were UNSAT; MLIR inputs parsed "
                "where declared. This does not establish source equivalence unless "
                "the obligations were generated by a trusted semantics frontend."
            ),
            metrics={
                "z3_result": "unsat",
                "z3_version": z3_version,
                "mlir_version": mlir_version,
                "smt2_obligations": len(program.smt2_files),
                "affine_files": affine_files_count,
                "affine_raw_result": affine_result,
                "mlir_files": len(program.mlir_files),
            },
        )


class _Profiler:
    def __init__(self, harness: LocalResearchHarness, context: _CandidateContext) -> None:
        self.harness = harness
        self.context = context

    def run(self, candidate: Candidate) -> StageResult:
        if self.context.error:
            return StageResult(
                Stage.HARDWARE, StageStatus.FAIL,
                artifact_digest=candidate.artifact_digest,
                detail=self.context.error,
            )
        program = self.context.program
        assert program is not None
        if not program.profile_command:
            return StageResult(
                Stage.HARDWARE, StageStatus.UNSUPPORTED,
                artifact_digest=candidate.artifact_digest,
                detail="candidate profile_command is not configured",
            )
        try:
            baseline_digest = artifact_digest(self.context.baseline.artifact_root)
            if (
                self.context.baseline.expected_digest
                and baseline_digest != self.context.baseline.expected_digest
            ):
                raise ValueError("baseline artifact digest mismatch")
            self.context.baseline_digest = baseline_digest
            shutil.copytree(self.context.baseline.artifact_root, self.context.baseline_root)
            if artifact_digest(self.context.baseline_root) != baseline_digest:
                raise ValueError("baseline artifact changed while creating workspace")
            self.context.baseline_work.mkdir()
        except (OSError, ValueError) as exc:
            return StageResult(
                Stage.HARDWARE, StageStatus.FAIL,
                artifact_digest=candidate.artifact_digest,
                detail=f"baseline artifact rejected: {exc}",
            )

        warmup_seconds: list[float] = []
        for _ in range(self.harness.warmups):
            for command, source_root, work_root in (
                (
                    self.context.baseline.profile_command,
                    self.context.baseline_root,
                    self.context.baseline_work,
                ),
                (
                    program.profile_command,
                    self.context.candidate_root,
                    self.context.candidate_work,
                ),
            ):
                outcome = self.harness._run_command(
                    command, work_root, source_root, program.timeout_seconds
                )
                if outcome.status is not StageStatus.PASS:
                    return StageResult(
                        Stage.HARDWARE, outcome.status,
                        duration_ms=outcome.duration_ms,
                        artifact_digest=candidate.artifact_digest,
                        detail=f"profile warmup failed: {_outcome_detail(outcome)}",
                    )
                warmup_seconds.append(outcome.duration_ms / 1000)

        startup_interval = max(warmup_seconds, default=0.0)
        cpu_period_seconds = _cgroup_cpu_period_seconds()
        duration_target = _profile_duration_target(
            minimum=self.harness.profile_min_duration_seconds,
            startup_interval=startup_interval,
            cpu_period_seconds=cpu_period_seconds,
        )
        # Both sides must perform identical work. A per-side time-based loop
        # would make a fast and a slow implementation take the same duration.
        batch_count = max(1, math.ceil(duration_target / min(warmup_seconds))) if warmup_seconds and min(warmup_seconds) > 0 else 1
        paired_samples: list[tuple[float, float]] = []
        pair_order = _profile_pair_order(
            self.harness.repetitions, seed=self.harness.profile_seed
        )
        started = time.perf_counter()
        cgroup_before = _cgroup_cpu_snapshot()
        for order in pair_order:
            if (
                self.harness.profile_budget_seconds is not None
                and time.perf_counter() - started >= self.harness.profile_budget_seconds
            ):
                return self._censored_result(
                    candidate,
                    started,
                    paired_samples,
                    order,
                    duration_target,
                    cgroup_before,
                )
            pair: dict[str, float] = {}
            for label in order:
                if label == "baseline":
                    command = self.context.baseline.profile_command
                    source_root = self.context.baseline_root
                    work_root = self.context.baseline_work
                else:
                    command = program.profile_command
                    source_root = self.context.candidate_root
                    work_root = self.context.candidate_work
                outcome = self.harness._run_command(
                    command,
                    work_root,
                    source_root,
                    program.timeout_seconds,
                    extra_env={
                        "ROUTEINFRA_PROFILE_BATCH_COUNT": str(batch_count)
                    },
                )
                if outcome.status is not StageStatus.PASS:
                    return StageResult(
                        Stage.HARDWARE, outcome.status,
                        duration_ms=(time.perf_counter() - started) * 1000,
                        artifact_digest=candidate.artifact_digest,
                        detail=f"profile run failed: {_outcome_detail(outcome)}",
                    )
                pair[label] = outcome.duration_ms / 1000
            paired_samples.append((pair["baseline"], pair["candidate"]))
        baseline_samples = [pair[0] for pair in paired_samples]
        candidate_samples = [pair[1] for pair in paired_samples]
        try:
            statistics_result = _paired_profile_summary(
                baseline_samples,
                candidate_samples,
                seed=self.harness.profile_seed,
                samples=10_000,
            )
        except ValueError as exc:
            return StageResult(
                Stage.HARDWARE, StageStatus.UNKNOWN,
                duration_ms=(time.perf_counter() - started) * 1000,
                artifact_digest=candidate.artifact_digest,
                detail=str(exc),
            )
        speedup = statistics_result["speedup"]
        baseline_median = statistics.median(baseline_samples)
        candidate_median = statistics.median(candidate_samples)
        cgroup_after = _cgroup_cpu_snapshot()
        execution_context = _execution_context(
            self.harness,
            program,
            self.context.baseline,
            candidate.artifact_digest,
            baseline_digest,
        )
        counter_metrics = self._collect_ncu(program)
        return StageResult(
            Stage.HARDWARE,
            StageStatus.PASS,
            duration_ms=(time.perf_counter() - started) * 1000,
            artifact_digest=candidate.artifact_digest,
            speedup=speedup,
            detail=(
                "isolated end-to-end process wall time; includes sandbox/process "
                "startup and is not a hardware-counter profile"
            ),
            metrics={
                "baseline_median_seconds": baseline_median,
                "candidate_median_seconds": candidate_median,
                "baseline_artifact_digest": baseline_digest,
                "profile_samples": self.harness.repetitions,
                "warmups": self.harness.warmups,
                "baseline_samples_seconds": json.dumps(baseline_samples),
                "candidate_samples_seconds": json.dumps(candidate_samples),
                "paired_samples_seconds": json.dumps(paired_samples),
                "pair_order": json.dumps(pair_order),
                "median_log_speedup": statistics_result["median_log_speedup"],
                "bootstrap_95_log_speedup_ci": json.dumps(
                    statistics_result["bootstrap_95_log_speedup_ci"]
                ),
                "paired_log_speedups": json.dumps(
                    statistics_result["paired_log_speedups"]
                ),
                "bootstrap_seed": self.harness.profile_seed,
                "bootstrap_samples": 10_000,
                "profile_min_duration_seconds": duration_target,
                "requested_workloads_per_sample": batch_count,
                "startup_interval_seconds": startup_interval,
                "cpu_period_seconds": cpu_period_seconds or "unavailable",
                "cgroup_cpu_before": json.dumps(cgroup_before, sort_keys=True),
                "cgroup_cpu_after": json.dumps(cgroup_after, sort_keys=True),
                "cgroup_cpu_delta": json.dumps(
                    _cgroup_cpu_delta(cgroup_before, cgroup_after), sort_keys=True
                ),
                "execution_context": json.dumps(
                    execution_context, sort_keys=True, separators=(",", ":")
                ),
                "execution_context_digest": _digest_text(
                    json.dumps(
                        execution_context, sort_keys=True, separators=(",", ":")
                    )
                ),
                **counter_metrics,
            },
        )

    def _censored_result(
        self,
        candidate: Candidate,
        started: float,
        paired_samples: list[tuple[float, float]],
        order: tuple[str, str],
        duration_target: float,
        cgroup_before: dict[str, int | str],
    ) -> StageResult:
        cgroup_after = _cgroup_cpu_snapshot()
        return StageResult(
            Stage.HARDWARE,
            StageStatus.UNKNOWN,
            duration_ms=(time.perf_counter() - started) * 1000,
            artifact_digest=candidate.artifact_digest,
            detail="profile budget exhausted between pairs; result is censored",
            metrics={
                "profile_outcome": "censored",
                "completed_pairs": len(paired_samples),
                "partial_paired_samples_seconds": json.dumps(paired_samples),
                "next_pair_order": json.dumps(order),
                "profile_min_duration_seconds": duration_target,
                "cgroup_cpu_before": json.dumps(cgroup_before, sort_keys=True),
                "cgroup_cpu_after": json.dumps(cgroup_after, sort_keys=True),
                "cgroup_cpu_delta": json.dumps(
                    _cgroup_cpu_delta(cgroup_before, cgroup_after), sort_keys=True
                ),
            },
        )

    def _collect_ncu(self, program: CandidateProgram) -> dict[str, object]:
        """Collect optional Nsight Compute CSV evidence without changing timing."""
        from .counter_feedback import counter_feedback

        if not self.harness.ncu_metrics:
            return {"hardware_counters_status": "not_requested"}
        if not self.harness.ncu_executable:
            return {
                "hardware_counters_status": "unavailable",
                "hardware_counters_tool": "ncu",
                "hardware_counters_detail": "ncu executable was not found",
            }
        outputs: dict[str, str] = {}
        failures: list[str] = []
        failure_classes: set[str] = set()
        for label, command, work_root, artifact_root in (
            (
                "baseline",
                self.context.baseline.profile_command,
                self.context.baseline_work,
                self.context.baseline_root,
            ),
            (
                "candidate",
                program.profile_command,
                self.context.candidate_work,
                self.context.candidate_root,
            ),
        ):
            outcome = self.harness._run_command(
                (
                    self.harness.ncu_executable,
                    "--csv",
                    "--page",
                    "raw",
                    "--target-processes",
                    "all",
                    "--metrics",
                    ",".join(self.harness.ncu_metrics),
                    "--",
                    *command,
                ),
                work_root,
                artifact_root,
                program.timeout_seconds,
            )
            if outcome.status is StageStatus.PASS:
                outputs[label] = outcome.stdout[-16_384:]
            else:
                detail = _outcome_detail(outcome)
                failure_class = (
                    "counter_permission_denied"
                    if "ERR_NVGPUCTRPERM" in detail
                    else outcome.status.value
                )
                failure_classes.add(failure_class)
                failures.append(f"{label}:{failure_class}:{_digest_text(detail)}")
        metrics: dict[str, object] = {
            "hardware_counters_tool": "ncu",
            "hardware_counters_requested": json.dumps(self.harness.ncu_metrics),
        }
        if failures:
            metrics.update(
                hardware_counters_status="unavailable",
                hardware_counters_failure_class=",".join(sorted(failure_classes)),
                hardware_counters_failure_digests=json.dumps(failures),
            )
        else:
            metrics.update(
                hardware_counters_status="collected",
                hardware_counters_baseline_csv=outputs["baseline"],
                hardware_counters_candidate_csv=outputs["candidate"],
                hardware_counters_comparison=json.dumps(counter_feedback(
                    outputs["baseline"], outputs["candidate"], self.harness.ncu_metrics,
                ), sort_keys=True),
            )
        return metrics


def _mlir_tool_root(mlir_opt: Path) -> Path:
    # Expected binary location is <prefix>/bin/mlir-opt.
    if mlir_opt.parent.name == "bin":
        return mlir_opt.parent.parent
    return mlir_opt.parent


def _z3_runtime(interpreter: str) -> tuple[tuple[str, ...], tuple[tuple[Path, str], ...]]:
    """Expose an external Python environment read-only inside the verifier sandbox."""
    executable = Path(os.path.abspath(interpreter))
    if not executable.is_absolute():
        return (interpreter,), ()
    system_roots = (Path("/usr"), Path("/bin"), Path("/lib"), Path("/lib64"))
    if any(executable == root or root in executable.parents for root in system_roots):
        return (interpreter,), ()
    root = executable.parent.parent if executable.parent.name == "bin" else executable.parent
    root = root.resolve()
    target = Path("/opt/routeinfra/z3-runtime")
    virtual_executable = target / executable.relative_to(root)
    return (str(virtual_executable),), ((root, str(target)),)


def _execution_context(
    harness: LocalResearchHarness,
    program: CandidateProgram,
    baseline: BaselineProgram,
    candidate_digest: str,
    baseline_digest: str,
) -> dict[str, object]:
    device_facts: dict[str, str] = {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "cpu_count": str(os.cpu_count() or "unknown"),
    }
    for variable in (
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "ZE_AFFINITY_MASK",
    ):
        if variable in os.environ:
            device_facts[variable.lower()] = os.environ[variable]
    try:
        cpu_info = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
        model_line = next(
            (line.split(":", 1)[1].strip() for line in cpu_info.splitlines()
             if line.lower().startswith("model name")),
            "",
        )
        if model_line:
            device_facts["cpu_model"] = model_line
    except OSError:
        pass

    for command, arguments, fact_name in (
        (
            "nvidia-smi",
            (
                "--query-gpu=name,uuid,driver_version,memory.total",
                "--format=csv,noheader,nounits",
            ),
            "nvidia_gpus",
        ),
        ("rocm-smi", ("--showproductname", "--showdriverversion"), "rocm_devices"),
    ):
        executable = shutil.which(command)
        if not executable:
            continue
        try:
            probe = subprocess.run(
                (executable, *arguments),
                capture_output=True,
                text=True,
                check=False,
                timeout=3,
                env={"PATH": "/usr/bin:/bin", "HOME": "/tmp"},
            )
        except (OSError, subprocess.TimeoutExpired):
            device_facts[f"{fact_name}_probe"] = "failed"
            continue
        device_facts[fact_name] = (
            probe.stdout.strip()[:8192] if probe.returncode == 0 else "unavailable"
        )

    # NVML can be unavailable even when CUDA workloads execute (for example,
    # after a host driver/library mismatch). Capture device identity through
    # PyTorch's CUDA runtime as an independent fallback.
    if not device_facts.get("nvidia_gpus", "").strip() or device_facts.get("nvidia_gpus") == "unavailable":
        try:
            import torch

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                device_facts["cuda_runtime_device"] = json.dumps(
                    {
                        "name": props.name,
                        "total_memory": props.total_memory,
                        "compute_capability": [props.major, props.minor],
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                )
        except Exception:
            device_facts["cuda_runtime_device"] = "unavailable"

    command_digests = {
        "build": _digest_text(json.dumps(program.build_command)),
        "correctness": _digest_text(json.dumps(program.correctness_command)),
        "integration": _digest_text(json.dumps(program.integration_command)),
        "candidate_profile": _digest_text(json.dumps(program.profile_command)),
        "baseline_profile": _digest_text(json.dumps(baseline.profile_command)),
    }
    return {
        "candidate_artifact_digest": candidate_digest,
        "baseline_artifact_digest": baseline_digest,
        "device_facts": device_facts,
        "command_digests": command_digests,
        "candidate_timeout_seconds": program.timeout_seconds,
        "warmups": harness.warmups,
        "repetitions": harness.repetitions,
        "memory_limit_mb": harness.memory_limit_mb,
    }


def _symbolic_failure(
    candidate: Candidate, detail: str, *, duration_ms: float = 0.0
) -> StageResult:
    return StageResult(
        Stage.SYMBOLIC,
        StageStatus.FAIL,
        duration_ms=duration_ms,
        artifact_digest=candidate.artifact_digest,
        failure_digest=_digest_text(detail),
        detail=detail,
    )


def _profile_pair_order(
    repetitions: int, *, seed: int
) -> tuple[tuple[str, str], ...]:
    if repetitions < 1:
        raise ValueError("repetitions must be >= 1")
    orders = [("baseline", "candidate")] * (repetitions // 2)
    orders += [("candidate", "baseline")] * (repetitions // 2)
    if repetitions % 2:
        orders.append(
            ("baseline", "candidate")
            if random.Random(seed).getrandbits(1)
            else ("candidate", "baseline")
        )
    random.Random(seed).shuffle(orders)
    return tuple(orders)


def _bootstrap_log_speedup_interval(
    paired_log_speedups: Sequence[float], *, seed: int, samples: int = 10_000
) -> tuple[float, float]:
    if not paired_log_speedups:
        raise ValueError("paired log-speedups must not be empty")
    if samples < 1:
        raise ValueError("bootstrap samples must be >= 1")
    if any(not math.isfinite(value) for value in paired_log_speedups):
        raise ValueError("paired log-speedups must be finite")
    rng = random.Random(seed)
    count = len(paired_log_speedups)
    estimates = sorted(
        statistics.median(rng.choices(paired_log_speedups, k=count))
        for _ in range(samples)
    )
    return estimates[int(0.025 * (samples - 1))], estimates[
        int(0.975 * (samples - 1))
    ]


def _paired_profile_summary(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    seed: int,
    samples: int = 10_000,
) -> dict[str, object]:
    if not baseline or len(baseline) != len(candidate):
        raise ValueError("paired timings must have the same non-zero length")
    if any(
        not math.isfinite(value) or value <= 0
        for value in (*baseline, *candidate)
    ):
        raise ValueError("paired timings must be positive finite values")
    paired = tuple(math.log(base / trial) for base, trial in zip(
        baseline, candidate, strict=True
    ))
    median_log_speedup = statistics.median(paired)
    return {
        "paired_log_speedups": paired,
        "median_log_speedup": median_log_speedup,
        "speedup": math.exp(median_log_speedup),
        "bootstrap_95_log_speedup_ci": _bootstrap_log_speedup_interval(
            paired, seed=seed, samples=samples
        ),
    }


def _profile_duration_target(
    *,
    minimum: float,
    startup_interval: float,
    cpu_period_seconds: float | None,
) -> float:
    """Double workload duration past process-start and cgroup scheduling scales."""
    threshold = max(
        minimum,
        startup_interval * 4,
        (cpu_period_seconds or 0.0) * 10,
    )
    target = minimum
    while target < threshold:
        target *= 2
    return target


def _current_cgroup_cpu_files() -> tuple[Path, Path] | None:
    try:
        membership = Path("/proc/self/cgroup").read_text()
        relative = next(
            line.split(":", 2)[2]
            for line in membership.splitlines()
            if line.startswith("0::")
        )
        directory = (Path("/sys/fs/cgroup") / relative.lstrip("/")).resolve()
        root = Path("/sys/fs/cgroup").resolve()
        if directory != root and root not in directory.parents:
            return None
        return directory / "cpu.max", directory / "cpu.stat"
    except (OSError, StopIteration):
        return None


def _cgroup_cpu_snapshot() -> dict[str, int | str]:
    files = _current_cgroup_cpu_files()
    if files is None:
        return {"status": "unavailable"}
    quota_path, stat_path = files
    snapshot: dict[str, int | str] = {"status": "available"}
    try:
        snapshot["cpu.max"] = quota_path.read_text().strip()
        for line in stat_path.read_text().splitlines():
            key, value = line.split()
            snapshot[key] = int(value)
    except (OSError, ValueError):
        return {"status": "unavailable"}
    return snapshot


def _cgroup_cpu_period_seconds() -> float | None:
    snapshot = _cgroup_cpu_snapshot()
    quota = snapshot.get("cpu.max")
    if not isinstance(quota, str):
        return None
    parts = quota.split()
    if len(parts) != 2:
        return None
    try:
        return int(parts[1]) / 1_000_000
    except ValueError:
        return None


def _cgroup_cpu_delta(
    before: Mapping[str, int | str], after: Mapping[str, int | str]
) -> dict[str, int | str]:
    delta: dict[str, int | str] = {
        "cpu.max_before": str(before.get("cpu.max", "unavailable")),
        "cpu.max_after": str(after.get("cpu.max", "unavailable")),
    }
    for key in ("usage_usec", "user_usec", "system_usec", "nr_periods",
                "nr_throttled", "throttled_usec"):
        start, end = before.get(key), after.get(key)
        if isinstance(start, int) and isinstance(end, int):
            delta[key] = end - start
    return delta


def _digest_text(text: str) -> str:
    return f"sha256:{hashlib.sha256(text.encode('utf-8')).hexdigest()}"


def _decode_output(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")[-16_384:]
    return value[-16_384:]


def _read_tail(stream: BinaryIO) -> str:
    stream.seek(0, os.SEEK_END)
    stream.seek(max(0, stream.tell() - 16_384))
    return stream.read().decode("utf-8", errors="replace")


def _outcome_detail(outcome: _CommandOutcome) -> str:
    parts = [part for part in (outcome.detail, outcome.stderr.strip()) if part]
    return "\n".join(parts)[-16_384:]
