# SPDX-License-Identifier: Apache-2.0
"""Tests for the standardized real-evidence benchmark runner."""

from __future__ import annotations

import pytest

from routeinfra.examples.real_evidence import main as real_evidence_main
from routeinfra.benchmark.real_evidence import (
    build_real_evidence_plan,
    run_real_evidence_plan,
)


def test_build_real_evidence_plan_for_all_profiles(tmp_path):
    plan = build_real_evidence_plan(
        model_path="/models/real",
        output_root=tmp_path / "real_evidence",
        remote_hybrid_dataset_path="/data/remote_hybrid.json",
        multi_gpu_dataset_path="/data/multi_gpu.json",
        remote_kv_endpoint="http://127.0.0.1:18080",
        remote_kv_model_config={
            "num_layers": 32,
            "num_kv_heads": 8,
            "head_size": 128,
        },
        python_executable="python",
    )

    assert plan.profiles == [
        "real_remote_hybrid",
        "real_multi_gpu",
        "real_long_context",
    ]
    assert plan.dataset_paths["real_remote_hybrid"] == "/data/remote_hybrid.json"
    assert plan.dataset_paths["real_multi_gpu"] == "/data/multi_gpu.json"
    assert plan.dataset_paths["real_long_context"] is None
    assert len(plan.commands) == 10
    assert plan.commands[0].label == "benchmark:real_remote_hybrid"
    assert "--remote-kv-endpoint" in plan.commands[0].command
    assert plan.commands[2].label == "validate:real_remote_hybrid"
    assert plan.commands[-1].label == "evidence-report:aggregate"


def test_build_real_evidence_plan_requires_remote_inputs_for_remote_profile(tmp_path):
    with pytest.raises(ValueError, match="需要 --remote-kv-endpoint"):
        build_real_evidence_plan(
            model_path="/models/real",
            output_root=tmp_path / "real_evidence",
            profiles=["real_remote_hybrid"],
            remote_hybrid_dataset_path="/data/remote_hybrid.json",
        )


def test_build_real_evidence_plan_requires_dataset_for_multi_gpu(tmp_path):
    with pytest.raises(ValueError, match="需要 --multi-gpu-dataset-path"):
        build_real_evidence_plan(
            model_path="/models/real",
            output_root=tmp_path / "real_evidence",
            profiles=["real_multi_gpu"],
        )


def test_run_real_evidence_plan_dry_run_prints_commands(tmp_path, capsys):
    plan = build_real_evidence_plan(
        model_path="/models/real",
        output_root=tmp_path / "real_evidence",
        profiles=["real_long_context"],
        python_executable="python",
    )

    run_real_evidence_plan(plan, dry_run=True, env={})
    captured = capsys.readouterr()

    assert "benchmark:real_long_context" in captured.out
    assert "validate:real_long_context" in captured.out
    assert "evidence-report:aggregate" in captured.out


def test_real_evidence_cli_dry_run(monkeypatch, capsys):
    monkeypatch.setattr(
        "sys.argv",
        [
            "routeinfra-real-evidence",
            "--model-path",
            "/models/real",
            "--remote-hybrid-dataset-path",
            "/data/remote_hybrid.json",
            "--multi-gpu-dataset-path",
            "/data/multi_gpu.json",
            "--remote-kv-endpoint",
            "http://127.0.0.1:18080",
            "--remote-kv-model-config-json",
            '{"num_layers":32,"num_kv_heads":8,"head_size":128}',
            "--output-root",
            "benchmark_results/real_evidence/test",
            "--dry-run",
        ],
    )

    exit_code = real_evidence_main()
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "benchmark:real_remote_hybrid" in captured.out
    assert "validate:real_multi_gpu" in captured.out
    assert "evidence-report:aggregate" in captured.out


def test_build_real_evidence_plan_legacy_dataset_falls_back_for_all_profiles(tmp_path):
    plan = build_real_evidence_plan(
        model_path="/models/real",
        dataset_path="/data/shared.json",
        output_root=tmp_path / "real_evidence",
        remote_kv_endpoint="http://127.0.0.1:18080",
        remote_kv_model_config={
            "num_layers": 32,
            "num_kv_heads": 8,
            "head_size": 128,
        },
    )

    assert plan.dataset_paths == {
        "real_remote_hybrid": "/data/shared.json",
        "real_multi_gpu": "/data/shared.json",
        "real_long_context": "/data/shared.json",
    }
