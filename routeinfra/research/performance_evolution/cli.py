# SPDX-License-Identifier: Apache-2.0
"""CLI for running a bounded local performance-evolution experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import uuid
from pathlib import Path
from typing import Any, Sequence

from .archive import Candidate, MAPElitesArchive
from .agent import OpenAICompatibleReActAgent
from .contracts import AssuranceLane
from .harness import (
    BaselineProgram,
    CandidateProgram,
    LocalResearchHarness,
    retain_artifact,
)
from .search import PerformanceEvolution, TrialRecord
from .store import SQLiteResearchStore


def run_manifest(path: str | Path) -> dict[str, Any]:
    """Run a seed evaluation and bounded ReAct search from a JSON manifest."""
    manifest_path = Path(path).resolve(strict=True)
    config = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("manifest root must be a JSON object")
    root = manifest_path.parent
    seed_config = _object(config, "seed")
    baseline_config = _object(config, "baseline")
    agent_config = _object(config, "agent")
    experiment_id = str(config.get("experiment_id", uuid.uuid4().hex))
    experiment_dir = _resolve_optional(
        root,
        config.get("experiment_dir", f".routeinfra-experiments/{experiment_id}"),
    )
    harness_config = config.get("harness", {})
    if not isinstance(harness_config, dict):
        raise ValueError("harness must be an object")
    lane = AssuranceLane(config.get("assurance_lane", AssuranceLane.EMPIRICAL.value))

    seed_program = _candidate_program(seed_config, root)
    baseline = BaselineProgram(
        artifact_root=_resolve(root, baseline_config, "artifact"),
        profile_command=_command(baseline_config, "profile_command"),
        expected_digest=baseline_config.get("expected_digest"),
    )
    for artifact_root in (seed_program.artifact_root, baseline.artifact_root):
        if (
            experiment_dir == artifact_root
            or experiment_dir.is_relative_to(artifact_root)
            or artifact_root.is_relative_to(experiment_dir)
        ):
            raise ValueError(
                "experiment_dir must be separate from seed and baseline artifact trees"
            )
    artifact_store_path = experiment_dir / "artifacts"
    store = SQLiteResearchStore(experiment_dir / "receipts.sqlite3")
    manifest_digest = f"sha256:{hashlib.sha256(manifest_path.read_bytes()).hexdigest()}"
    store.create_experiment(experiment_id, manifest_digest=manifest_digest)
    harness = LocalResearchHarness(
        programs={},
        baseline=baseline,
        z3_python=harness_config.get("z3_python"),
        mlir_opt=harness_config.get("mlir_opt"),
        mlir_library_dirs=_resolve_mounts(root, harness_config, "mlir_library_dirs"),
        sandbox_executable=harness_config.get("sandbox_executable"),
        read_only_mounts=_resolve_mounts(root, harness_config, "read_only_mounts"),
        python_path_mounts=_resolve_mounts(
            root, harness_config, "python_path_mounts"
        ),
        device_mounts=_resolve_mounts(root, harness_config, "device_mounts"),
        warmups=int(harness_config.get("warmups", 1)),
        repetitions=int(harness_config.get("repetitions", 5)),
        solver_timeout_ms=int(harness_config.get("solver_timeout_ms", 10_000)),
        lane=lane,
        memory_limit_mb=harness_config.get("memory_limit_mb", 32_768),
        ncu_executable=harness_config.get("ncu_executable"),
        ncu_metrics=tuple(harness_config.get("ncu_metrics", ())),
    )
    seed_digest = harness.register_program(seed_program)
    _, seed_artifact = retain_artifact(seed_program.artifact_root, artifact_store_path)
    baseline_digest, _ = retain_artifact(baseline.artifact_root, artifact_store_path)
    store.append_event(
        experiment_id,
        "artifacts_registered",
        {
            "seed_digest": seed_digest,
            "baseline_digest": baseline_digest,
            "seed_artifact": str(seed_artifact),
        },
    )
    seed = Candidate(
        candidate_id=str(seed_config.get("candidate_id", "seed")),
        artifact_digest=seed_digest,
        niche=tuple(seed_config.get("niche", (0,))),
    )
    seed_evaluation = harness.evaluate(seed)

    agent = OpenAICompatibleReActAgent(
        harness=harness,
        endpoint=str(agent_config["endpoint"]),
        model=str(agent_config["model"]),
        allowed_paths=tuple(agent_config["allowed_paths"]),
        api_key_env=str(agent_config.get("api_key_env", "OPENAI_API_KEY")),
        timeout_seconds=float(agent_config.get("timeout_seconds", 90)),
        max_file_bytes=int(agent_config.get("max_file_bytes", 128_000)),
        max_response_bytes=int(agent_config.get("max_response_bytes", 256_000)),
        temperature=float(agent_config.get("temperature", 0.2)),
        artifact_store=artifact_store_path,
    )
    search = PerformanceEvolution(
        archive=MAPElitesArchive(lane=lane),
        agent=agent,
        evaluator=harness,
    )
    store.append_evaluation(
        experiment_id,
        seed,
        seed_evaluation,
        retained=seed_evaluation.evidence.eligible_for_archive,
    )
    try:
        result = search.run(
            seed=seed,
            seed_evaluation=seed_evaluation,
            budget=int(config.get("budget", 1)),
            on_trial=lambda trial: _persist_trial(store, experiment_id, trial),
        )
    except Exception as exc:
        store.append_event(
            experiment_id,
            "search_failed",
            {
                "error_type": type(exc).__name__,
                "error_digest": f"sha256:{hashlib.sha256(str(exc).encode()).hexdigest()}",
            },
        )
        raise
    return {
        "seed": _evaluation_summary(seed, seed_evaluation),
        "trials": [
            {
                "parent_id": trial.parent_id,
                "candidate_id": trial.candidate.candidate_id,
                "artifact_digest": trial.candidate.artifact_digest,
                "hypothesis": trial.diagnosis.hypothesis,
                "retained": trial.retained,
                "evaluation": _evaluation_summary(trial.candidate, trial.evaluation),
            }
            for trial in result.trials
        ],
        "best_candidate_id": result.best_candidate.candidate_id,
        "best_artifact_digest": result.best_candidate.artifact_digest,
        "baseline_artifact_digest": baseline_digest,
        "assurance_lane": lane.value,
        "experiment_id": experiment_id,
        "experiment_dir": str(experiment_dir),
        "receipt_database": str(store.path),
        "event_count": len(store.list_events(experiment_id)),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a sandboxed RouteInfra performance-evolution experiment."
    )
    parser.add_argument("manifest", type=Path, help="path to the JSON experiment manifest")
    args = parser.parse_args(argv)
    try:
        result = run_manifest(args.manifest)
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _object(config: dict[str, Any], key: str) -> dict[str, Any]:
    value = config.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be an object")
    return value


def _resolve(root: Path, config: dict[str, Any], key: str) -> Path:
    value = config.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty path")
    path = Path(value)
    return (root / path).resolve() if not path.is_absolute() else path.resolve()


def _resolve_optional(root: Path, value: Any) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("experiment_dir must be a non-empty path")
    path = Path(value)
    return (root / path).resolve() if not path.is_absolute() else path.resolve()


def _resolve_mounts(
    root: Path, config: dict[str, Any], key: str
) -> tuple[Path, ...]:
    values = config.get(key, ())
    if not isinstance(values, (list, tuple)) or any(
        not isinstance(value, str) for value in values
    ):
        raise ValueError(f"{key} must be an array of paths")
    return tuple(
        (root / Path(value)).resolve()
        if not Path(value).is_absolute()
        else Path(value).resolve()
        for value in values
    )


def _command(config: dict[str, Any], key: str) -> tuple[str, ...]:
    value = config.get(key)
    if not isinstance(value, list) or not value or any(not isinstance(x, str) for x in value):
        raise ValueError(f"{key} must be a non-empty array of strings")
    return tuple(value)


def _candidate_program(config: dict[str, Any], root: Path) -> CandidateProgram:
    return CandidateProgram(
        artifact_root=_resolve(root, config, "artifact"),
        build_command=_command(config, "build_command"),
        correctness_command=_command(config, "correctness_command"),
        mlir_files=tuple(config.get("mlir_files", ())),
        smt2_files=tuple(config.get("smt2_files", ())),
        affine_files=tuple(config.get("affine_files", ())),
        affine_tile_sizes=(
            tuple(config["affine_tile_sizes"])
            if "affine_tile_sizes" in config
            else None
        ),
        affine_original_loop_order=tuple(
            config.get("affine_original_loop_order", ("i", "j"))
        ),
        integration_command=tuple(config.get("integration_command", ())),
        profile_command=tuple(config.get("profile_command", ())),
        timeout_seconds=float(config.get("timeout_seconds", 120)),
    )


def _evaluation_summary(candidate: Candidate, evaluation: Any) -> dict[str, Any]:
    return {
        "candidate_id": candidate.candidate_id,
        "artifact_digest": candidate.artifact_digest,
        "eligible_for_archive": evaluation.evidence.eligible_for_archive,
        "receipt_id": evaluation.evidence.receipt_id,
        "speedup": evaluation.evidence.speedup,
        "diagnostic_card": evaluation.diagnostic_card,
        "stages": [
            {
                "stage": item.stage.value,
                "status": item.status.value,
                "detail": item.detail,
                "metrics": item.metrics,
            }
            for item in evaluation.stage_results
        ],
    }


def _persist_trial(
    store: SQLiteResearchStore,
    experiment_id: str,
    trial: TrialRecord,
) -> None:
    store.append_evaluation(
        experiment_id,
        trial.candidate,
        trial.evaluation,
        diagnosis={
            "bottleneck": trial.diagnosis.bottleneck,
            "hypothesis": trial.diagnosis.hypothesis,
            "evidence_refs": list(trial.diagnosis.evidence_refs),
        },
        retained=trial.retained,
    )


if __name__ == "__main__":
    raise SystemExit(main())
