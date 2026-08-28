# SPDX-License-Identifier: Apache-2.0
"""Tests for real-evidence artifact validation helpers."""

from __future__ import annotations

import json

from routeinfra.benchmark.validator import (
    render_real_evidence_validation_markdown,
    validate_real_evidence_artifact,
    write_real_evidence_validation_report,
)
from routeinfra.examples.real_evidence_validate import main as validate_main


def _write_record(
    path,
    *,
    profile: str,
    model_path: str = "/models/real",
    remote_kv_endpoint: str | None = None,
    gpu_count: int = 1,
    prompt_tokens: int = 512,
    dummy_result: bool = False,
) -> None:
    tensor_parallel_size = 2 if profile == "real_multi_gpu" else 1
    path.write_text(
        json.dumps(
            {
                "schema_version": "2.0",
                "case": {
                    "name": f"{profile}_case",
                    "framework": "fusion_infer",
                    "config_profile": profile,
                    "preset": "remote_hybrid" if profile == "real_remote_hybrid" else "research",
                    "cache_policy": "remote_hybrid" if remote_kv_endpoint else "local_paged",
                    "model_path": model_path,
                    "remote_kv_endpoint": remote_kv_endpoint,
                    "input_len": 512,
                    "output_len": 128,
                    "batch_size": 1,
                    "tensor_parallel_size": tensor_parallel_size,
                    "pipeline_parallel_size": 1,
                },
                "hardware": {
                    "cuda_available": gpu_count > 0,
                    "gpu_count": gpu_count,
                },
                "metrics": {
                    "request_count": 1,
                    "prompt_tokens": prompt_tokens,
                    "tokens_per_second": 100.0,
                },
                "request_metrics": [
                    {
                        "request_id": "req-0",
                        "prompt_tokens": prompt_tokens,
                    }
                ],
                "result_metadata": {
                    "dummy_result": dummy_result,
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def test_validate_real_evidence_artifact_passes_for_real_remote_profile(tmp_path):
    root_dir = tmp_path / "real_remote_hybrid"
    root_dir.mkdir(parents=True)
    _write_record(
        root_dir / "remote_case.json",
        profile="real_remote_hybrid",
        remote_kv_endpoint="http://127.0.0.1:18080",
    )

    summary = validate_real_evidence_artifact(root_dir, profile="real_remote_hybrid")
    markdown = render_real_evidence_validation_markdown(summary)
    outputs = write_real_evidence_validation_report(
        root_dir,
        output_dir=root_dir / "report",
        profile="real_remote_hybrid",
    )

    assert summary["status"] == "pass"
    assert summary["eligible_record_count"] == 1
    assert "real evidence" in markdown.lower()
    assert outputs["summary_json"].exists()
    assert outputs["markdown"].exists()


def test_validate_real_evidence_artifact_fails_for_insufficient_long_context(tmp_path):
    root_dir = tmp_path / "real_long_context"
    root_dir.mkdir(parents=True)
    _write_record(
        root_dir / "long_case.json",
        profile="real_long_context",
        prompt_tokens=2048,
    )

    summary = validate_real_evidence_artifact(root_dir, profile="real_long_context")

    assert summary["status"] == "fail"
    assert summary["invalid_record_count"] == 1
    assert summary["records"][0]["failures"] == [
        "long-context profile requires actual tokenized prompt >= 4096"
    ]


def test_real_evidence_validate_cli_returns_nonzero_for_invalid_artifact(tmp_path, monkeypatch, capsys):
    root_dir = tmp_path / "real_multi_gpu"
    root_dir.mkdir(parents=True)
    _write_record(
        root_dir / "multi_gpu_case.json",
        profile="real_multi_gpu",
        gpu_count=1,
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "routeinfra-real-evidence-validate",
            str(root_dir),
            "--profile",
            "real_multi_gpu",
            "--output-dir",
            str(root_dir / "report"),
        ],
    )

    exit_code = validate_main()
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "real_evidence_validation.summary.json" in captured.out
