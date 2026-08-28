# SPDX-License-Identifier: Apache-2.0
"""Reusable benchmark safety gates for CI and release workflows."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REMOTE_ENDPOINT = "http://127.0.0.1:18080"
DEFAULT_REMOTE_MODEL_CONFIG = {
    "num_layers": 2,
    "num_kv_heads": 4,
    "head_size": 8,
}


@dataclass(frozen=True)
class SafetyGateSpec:
    name: str
    command: tuple[str, ...]
    expected_patterns: tuple[str, ...]


def _build_dummy_fallback_config(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                'schema_version: "1.0"',
                "profiles:",
                "  research:",
                "    extra:",
                "      allow_dummy_fallback: true",
                "",
            ]
        ),
        encoding="utf-8",
    )


def build_safety_gate_specs(
    *,
    python_executable: str,
    model_path: str,
    dataset_path: str,
    output_root: Path,
    temp_root: Path,
    benchmark_module: str = "routeinfra.examples.benchmark",
    remote_endpoint: str = DEFAULT_REMOTE_ENDPOINT,
    remote_model_config: dict[str, int] | None = None,
) -> list[SafetyGateSpec]:
    output_root = Path(output_root)
    temp_root = Path(temp_root)
    config_path = temp_root / "benchmark_dummy_gate.yaml"
    missing_model_path = temp_root / "nonexistent-benchmark-model"
    _build_dummy_fallback_config(config_path)

    remote_model_config = dict(remote_model_config or DEFAULT_REMOTE_MODEL_CONFIG)
    remote_model_config_json = json.dumps(remote_model_config, ensure_ascii=False, separators=(",", ":"))

    return [
        SafetyGateSpec(
            name="benchmark_dummy_result_must_fail",
            command=(
                python_executable,
                "-m",
                benchmark_module,
                "--config",
                str(config_path),
                "--model-path",
                str(missing_model_path),
                "--framework",
                "fusion_infer",
                "--preset",
                "research",
                "--device",
                "cpu",
                "--input-len",
                "4",
                "--output-len",
                "2",
                "--num-samples",
                "1",
                "--concurrency",
                "1",
                "--cache-policies",
                "local_inmemory",
                "--schedule-policies",
                "fifo",
                "--output-dir",
                str(output_root / "dummy_result_should_fail"),
            ),
            expected_patterns=("produced dummy result",),
        ),
        SafetyGateSpec(
            name="real_remote_kv_stub_fallback_must_fail",
            command=(
                python_executable,
                "-m",
                benchmark_module,
                "--model-path",
                str(model_path),
                "--framework",
                "fusion_infer",
                "--preset",
                "remote_hybrid",
                "--device",
                "auto",
                "--dataset",
                str(dataset_path),
                "--num-samples",
                "1",
                "--concurrency",
                "1",
                "--cache-policies",
                "remote_hybrid",
                "--schedule-policies",
                "fifo",
                "--remote-kv-endpoint",
                remote_endpoint,
                "--remote-kv-model-config-json",
                remote_model_config_json,
                "--output-dir",
                str(output_root / "remote_stub_should_fail"),
            ),
            expected_patterns=("stub 模式", "远程 KV 初始化失败并进入 stub 模式"),
        ),
    ]


def _run_failure_gate(
    spec: SafetyGateSpec,
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
) -> None:
    completed = subprocess.run(
        list(spec.command),
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    combined_output = "\n".join(
        item for item in [completed.stdout, completed.stderr] if item
    )

    if completed.returncode == 0:
        raise RuntimeError(
            f"safety gate `{spec.name}` unexpectedly succeeded:\n"
            f"$ {shlex.join(spec.command)}\n{combined_output}".rstrip()
        )

    if not any(pattern in combined_output for pattern in spec.expected_patterns):
        raise RuntimeError(
            f"safety gate `{spec.name}` failed with unexpected output:\n"
            f"$ {shlex.join(spec.command)}\n"
            f"expected one of: {', '.join(spec.expected_patterns)}\n"
            f"{combined_output}".rstrip()
        )


def run_safety_gates(
    *,
    model_path: str,
    dataset_path: str,
    output_root: str | Path,
    python_executable: str = sys.executable,
    benchmark_module: str = "routeinfra.examples.benchmark",
    remote_endpoint: str = DEFAULT_REMOTE_ENDPOINT,
    remote_model_config: dict[str, int] | None = None,
    cwd: str | Path = REPO_ROOT,
    env: dict[str, str] | None = None,
) -> None:
    output_root_path = Path(output_root)
    output_root_path.mkdir(parents=True, exist_ok=True)
    cwd_path = Path(cwd)
    runtime_env = dict(os.environ if env is None else env)

    with tempfile.TemporaryDirectory(prefix="benchmark_safety_gates_", dir=str(output_root_path)) as temp_dir:
        specs = build_safety_gate_specs(
            python_executable=python_executable,
            model_path=model_path,
            dataset_path=dataset_path,
            output_root=output_root_path,
            temp_root=Path(temp_dir),
            benchmark_module=benchmark_module,
            remote_endpoint=remote_endpoint,
            remote_model_config=remote_model_config,
        )
        for spec in specs:
            print(f"[safety-gate] {spec.name}")
            print(f"$ {shlex.join(spec.command)}")
            _run_failure_gate(spec, cwd=cwd_path, env=runtime_env)
            print(f"[safety-gate] {spec.name}: passed")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run benchmark safety gates that must fail to protect the evidence chain")
    parser.add_argument("--model-path", required=True, help="Existing local model path for the real-remote-KV stub fallback gate")
    parser.add_argument("--dataset", required=True, help="Dataset path for the real-remote-KV stub fallback gate")
    parser.add_argument("--output-root", default="benchmark_results/safety_gates", help="Directory for temporary outputs")
    parser.add_argument("--remote-endpoint", default=DEFAULT_REMOTE_ENDPOINT, help="Real remote KV endpoint that should fail into stub mode")
    parser.add_argument(
        "--remote-model-config-json",
        default=json.dumps(DEFAULT_REMOTE_MODEL_CONFIG, ensure_ascii=False, separators=(",", ":")),
        help="JSON object used as remote_kv_model_config for the real remote KV gate",
    )
    args = parser.parse_args(argv)

    try:
        remote_model_config = json.loads(args.remote_model_config_json)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"--remote-model-config-json 需为合法 JSON 对象: {exc}") from exc
    if not isinstance(remote_model_config, dict):
        raise SystemExit("--remote-model-config-json 需为 JSON 对象")

    run_safety_gates(
        model_path=args.model_path,
        dataset_path=args.dataset,
        output_root=args.output_root,
        remote_endpoint=args.remote_endpoint,
        remote_model_config=remote_model_config,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
