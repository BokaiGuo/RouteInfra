# SPDX-License-Identifier: Apache-2.0
"""Standardized collection path for real-evidence benchmark runs."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "benchmark_real_evidence.yaml"
DEFAULT_PROFILES = ("real_remote_hybrid", "real_multi_gpu", "real_long_context")


@dataclass(frozen=True)
class RealEvidenceProfileSpec:
    name: str
    description: str
    requires_dataset: bool
    requires_remote_kv: bool


PROFILE_SPECS = {
    "real_remote_hybrid": RealEvidenceProfileSpec(
        name="real_remote_hybrid",
        description="Real remote KV evidence run on non-mock backend.",
        requires_dataset=True,
        requires_remote_kv=True,
    ),
    "real_multi_gpu": RealEvidenceProfileSpec(
        name="real_multi_gpu",
        description="Real multi-GPU evidence run for local research path.",
        requires_dataset=True,
        requires_remote_kv=False,
    ),
    "real_long_context": RealEvidenceProfileSpec(
        name="real_long_context",
        description="Real long-context evidence run for local research path.",
        requires_dataset=False,
        requires_remote_kv=False,
    ),
}


@dataclass(frozen=True)
class PlannedCommand:
    label: str
    command: tuple[str, ...]


@dataclass(frozen=True)
class RealEvidencePlan:
    config_path: str
    output_root: str
    model_path: str
    tokenizer_path: str | None
    dataset_paths: dict[str, str | None]
    profiles: list[str]
    commands: list[PlannedCommand]


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def parse_profiles(values: Sequence[str] | None) -> list[str]:
    if not values:
        return list(DEFAULT_PROFILES)
    profiles: list[str] = []
    for raw in values:
        for item in str(raw).split(","):
            normalized = item.strip()
            if not normalized:
                continue
            if normalized not in PROFILE_SPECS:
                available = ", ".join(sorted(PROFILE_SPECS))
                raise ValueError(f"未知 real evidence profile: {normalized}；可用值: {available}")
            if normalized not in profiles:
                profiles.append(normalized)
    return profiles


def _render_flag(flag: str, value: str | None) -> list[str]:
    if value in (None, ""):
        return []
    return [flag, value]


def _resolve_profile_dataset_paths(
    *,
    dataset_path: str | None,
    remote_hybrid_dataset_path: str | None,
    multi_gpu_dataset_path: str | None,
    long_context_dataset_path: str | None,
) -> dict[str, str | None]:
    return {
        "real_remote_hybrid": remote_hybrid_dataset_path or dataset_path,
        "real_multi_gpu": multi_gpu_dataset_path or dataset_path,
        "real_long_context": long_context_dataset_path or dataset_path,
    }


def build_real_evidence_plan(
    *,
    model_path: str,
    output_root: str | Path,
    profiles: Sequence[str] | None = None,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    python_executable: str = sys.executable,
    tokenizer_path: str | None = None,
    remote_hybrid_dataset_path: str | None = None,
    multi_gpu_dataset_path: str | None = None,
    long_context_dataset_path: str | None = None,
    dataset_path: str | None = None,
    remote_kv_endpoint: str | None = None,
    remote_kv_model_config: dict[str, object] | None = None,
) -> RealEvidencePlan:
    selected_profiles = parse_profiles(profiles)
    commands: list[PlannedCommand] = []
    output_root_path = Path(output_root)
    config_path_str = str(Path(config_path))
    dataset_paths = _resolve_profile_dataset_paths(
        dataset_path=dataset_path,
        remote_hybrid_dataset_path=remote_hybrid_dataset_path,
        multi_gpu_dataset_path=multi_gpu_dataset_path,
        long_context_dataset_path=long_context_dataset_path,
    )

    for profile in selected_profiles:
        spec = PROFILE_SPECS[profile]
        profile_dataset_path = dataset_paths.get(profile)
        if spec.requires_dataset and not profile_dataset_path:
            if profile == "real_remote_hybrid":
                raise ValueError(f"profile `{profile}` 需要 --remote-hybrid-dataset-path")
            if profile == "real_multi_gpu":
                raise ValueError(f"profile `{profile}` 需要 --multi-gpu-dataset-path")
            raise ValueError(f"profile `{profile}` 需要显式 dataset 输入")
        if spec.requires_remote_kv:
            if not remote_kv_endpoint:
                raise ValueError(f"profile `{profile}` 需要 --remote-kv-endpoint")
            if not remote_kv_model_config:
                raise ValueError(f"profile `{profile}` 需要 --remote-kv-model-config-json")

        profile_output = output_root_path / profile
        observability_jsonl = profile_output / "observability.jsonl"
        benchmark_cmd = [
            python_executable,
            "-m",
            "routeinfra.examples.benchmark",
            "--config",
            config_path_str,
            "--profile",
            profile,
            "--model-path",
            model_path,
            "--output-dir",
            str(profile_output),
            "--observability-jsonl",
            str(observability_jsonl),
        ]
        benchmark_cmd.extend(_render_flag("--tokenizer-path", tokenizer_path))
        if profile_dataset_path:
            benchmark_cmd.extend(["--dataset", profile_dataset_path])
        if spec.requires_remote_kv:
            benchmark_cmd.extend(["--remote-kv-endpoint", str(remote_kv_endpoint)])
            benchmark_cmd.extend(
                [
                    "--remote-kv-model-config-json",
                    json.dumps(remote_kv_model_config, ensure_ascii=False, separators=(",", ":")),
                ]
            )
        commands.append(
            PlannedCommand(
                label=f"benchmark:{profile}",
                command=tuple(benchmark_cmd),
            )
        )
        commands.append(
            PlannedCommand(
                label=f"observability:{profile}",
                command=(
                    python_executable,
                    "-m",
                    "routeinfra.examples.observability_report",
                    str(observability_jsonl),
                    "--output-dir",
                    str(profile_output / "report"),
                    "--report-name",
                    "observability_report",
                ),
            )
        )
        commands.append(
            PlannedCommand(
                label=f"validate:{profile}",
                command=(
                    python_executable,
                    "-m",
                    "routeinfra.examples.real_evidence_validate",
                    str(profile_output),
                    "--profile",
                    profile,
                    "--output-dir",
                    str(profile_output / "report"),
                    "--report-name",
                    "real_evidence_validation",
                ),
            )
        )

    commands.append(
        PlannedCommand(
            label="evidence-report:aggregate",
            command=(
                python_executable,
                "-m",
                "routeinfra.examples.evidence_report",
                str(output_root_path),
                "--output-dir",
                str(output_root_path / "report"),
                "--report-name",
                "evidence_maturity_report",
            ),
        )
    )

    return RealEvidencePlan(
        config_path=config_path_str,
        output_root=str(output_root_path),
        model_path=model_path,
        tokenizer_path=tokenizer_path,
        dataset_paths=dataset_paths,
        profiles=selected_profiles,
        commands=commands,
    )


def write_plan_manifest(plan: RealEvidencePlan, destination: Path) -> Path:
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config_path": plan.config_path,
        "output_root": plan.output_root,
        "model_path": plan.model_path,
        "tokenizer_path": plan.tokenizer_path,
        "dataset_paths": plan.dataset_paths,
        "profiles": plan.profiles,
        "commands": [
            {
                "label": item.label,
                "command": list(item.command),
            }
            for item in plan.commands
        ],
    }
    target = destination / "real_evidence_collection.plan.json"
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def run_real_evidence_plan(
    plan: RealEvidencePlan,
    *,
    cwd: str | Path = REPO_ROOT,
    env: dict[str, str] | None = None,
    dry_run: bool = False,
) -> None:
    cwd_path = Path(cwd)
    runtime_env = dict(os.environ)
    if env:
        runtime_env.update(env)

    print(f"Output root: {plan.output_root}")
    print(f"Profiles: {', '.join(plan.profiles)}")
    for item in plan.commands:
        print(f"[real-evidence] {item.label}")
        print(f"$ {shlex.join(item.command)}")
        if dry_run:
            continue
        completed = subprocess.run(
            list(item.command),
            cwd=str(cwd_path),
            env=runtime_env,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"real evidence step `{item.label}` failed with exit code {completed.returncode}"
            )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run standardized real-evidence benchmark profiles")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--profile", action="append", dest="profiles", default=None)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--tokenizer-path", default=None)
    parser.add_argument("--remote-hybrid-dataset-path", default=None)
    parser.add_argument("--multi-gpu-dataset-path", default=None)
    parser.add_argument("--long-context-dataset-path", default=None)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--remote-kv-endpoint", default=None)
    parser.add_argument("--remote-kv-model-config-json", default=None)
    parser.add_argument("--output-root", default=f"benchmark_results/real_evidence/{utc_timestamp()}")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    remote_kv_model_config = None
    if args.remote_kv_model_config_json:
        try:
            remote_kv_model_config = json.loads(args.remote_kv_model_config_json)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"--remote-kv-model-config-json 需为合法 JSON 对象: {exc}") from exc
        if not isinstance(remote_kv_model_config, dict):
            raise SystemExit("--remote-kv-model-config-json 需为 JSON 对象")

    plan = build_real_evidence_plan(
        model_path=args.model_path,
        tokenizer_path=args.tokenizer_path,
        output_root=args.output_root,
        profiles=args.profiles,
        config_path=args.config,
        remote_hybrid_dataset_path=args.remote_hybrid_dataset_path,
        multi_gpu_dataset_path=args.multi_gpu_dataset_path,
        long_context_dataset_path=args.long_context_dataset_path,
        dataset_path=args.dataset,
        remote_kv_endpoint=args.remote_kv_endpoint,
        remote_kv_model_config=remote_kv_model_config,
    )

    if not args.dry_run:
        output_root_path = Path(plan.output_root)
        output_root_path.mkdir(parents=True, exist_ok=True)
        manifest_path = write_plan_manifest(plan, output_root_path)
        print(f"Plan manifest: {manifest_path}")

    run_real_evidence_plan(
        plan,
        dry_run=args.dry_run,
    )
    return 0
