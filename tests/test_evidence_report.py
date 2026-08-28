# SPDX-License-Identifier: Apache-2.0
"""Tests for benchmark evidence-maturity helpers."""

from __future__ import annotations

import json

from routeinfra.benchmark.evidence import (
    classify_benchmark_case_evidence,
    render_evidence_maturity_markdown,
    summarize_evidence_maturity,
    write_evidence_maturity_report,
)


def _write_case_record(
    path,
    *,
    name: str,
    model_path: str,
    preset: str,
    input_len: int,
    output_len: int,
    config_profile: str | None = None,
    remote_kv_endpoint: str | None = None,
    cuda_available: bool = False,
    gpu_count: int = 0,
    dummy_result: bool = False,
    tensor_parallel_size: int = 1,
    pipeline_parallel_size: int = 1,
    request_metrics: list[dict[str, object]] | None = None,
) -> None:
    path.write_text(
        json.dumps(
            {
                "schema_version": "2.0",
                "case": {
                    "name": name,
                    "framework": "fusion_infer",
                    "config_profile": config_profile,
                    "preset": preset,
                    "cache_policy": "remote_hybrid" if remote_kv_endpoint else "local_paged",
                    "model_path": model_path,
                    "remote_kv_endpoint": remote_kv_endpoint,
                    "input_len": input_len,
                    "output_len": output_len,
                    "batch_size": 1,
                    "tensor_parallel_size": tensor_parallel_size,
                    "pipeline_parallel_size": pipeline_parallel_size,
                },
                "hardware": {
                    "cuda_available": cuda_available,
                    "gpu_count": gpu_count,
                },
                "metrics": {
                    "tokens_per_second": 100.0,
                    "request_count": len(request_metrics or []),
                    "prompt_tokens": sum(
                        int(item.get("prompt_tokens") or 0) for item in (request_metrics or [])
                    ),
                },
                "result_metadata": {
                    "dummy_result": dummy_result,
                },
                "request_metrics": request_metrics or [],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def test_classify_benchmark_case_evidence_marks_mock_self_proven():
    record = {
        "case": {
            "name": "hybrid_mock_case",
            "framework": "fusion_infer",
            "preset": "remote_hybrid",
            "cache_policy": "remote_hybrid",
            "model_path": ".ci_tiny_model",
            "remote_kv_endpoint": "mock://kv",
            "input_len": 32,
            "output_len": 16,
            "batch_size": 1,
            "tensor_parallel_size": 1,
            "pipeline_parallel_size": 1,
        },
        "hardware": {
            "cuda_available": False,
            "gpu_count": 0,
        },
        "result_metadata": {},
    }

    summary = classify_benchmark_case_evidence(record)

    assert summary["status"] == "mock_self_proven"
    assert "model path is a CI fixture or dummy model" in summary["reasons"]
    assert "remote KV endpoint is mock://" in summary["reasons"]


def test_classify_benchmark_case_evidence_uses_actual_prompt_tokens_for_long_context():
    record = {
        "case": {
            "name": "long_context_declared_only",
            "framework": "fusion_infer",
            "config_profile": "real_long_context",
            "preset": "research",
            "cache_policy": "local_paged",
            "model_path": "/models/real",
            "remote_kv_endpoint": None,
            "input_len": 4096,
            "output_len": 512,
            "batch_size": 1,
            "tensor_parallel_size": 1,
            "pipeline_parallel_size": 1,
        },
        "hardware": {
            "cuda_available": True,
            "gpu_count": 1,
        },
        "metrics": {
            "request_count": 1,
            "prompt_tokens": 1024,
        },
        "request_metrics": [
            {
                "request_id": "req-0",
                "prompt_tokens": 1024,
            }
        ],
        "result_metadata": {},
    }

    summary = classify_benchmark_case_evidence(record)

    assert summary["status"] == "looks_closed"
    assert summary["declared_long_context"] is True
    assert summary["long_context"] is False
    assert summary["actual_prompt_token_stats"]["max"] == 1024
    assert any("actual tokenized prompt max=1024 < 4096" in reason for reason in summary["reasons"])


def test_classify_benchmark_case_evidence_requires_hardware_for_multi_gpu():
    record = {
        "case": {
            "name": "multi_gpu_declared_only",
            "framework": "fusion_infer",
            "config_profile": "real_multi_gpu",
            "preset": "research",
            "cache_policy": "local_paged",
            "model_path": "/models/real",
            "remote_kv_endpoint": None,
            "input_len": 512,
            "output_len": 128,
            "batch_size": 4,
            "tensor_parallel_size": 2,
            "pipeline_parallel_size": 1,
        },
        "hardware": {
            "cuda_available": True,
            "gpu_count": 1,
        },
        "metrics": {
            "request_count": 1,
            "prompt_tokens": 512,
        },
        "request_metrics": [
            {
                "request_id": "req-0",
                "prompt_tokens": 512,
            }
        ],
        "result_metadata": {},
    }

    summary = classify_benchmark_case_evidence(record)

    assert summary["status"] == "looks_closed"
    assert summary["declared_multi_gpu"] is True
    assert summary["multi_gpu"] is False
    assert summary["gpu_count"] == 1
    assert summary["remote_backend_mode"] == "local_only"
    assert any("gpu_count=1" in reason for reason in summary["reasons"])


def test_evidence_maturity_report_helpers(tmp_path):
    root_dir = tmp_path / "smoke"
    local_dir = root_dir / "fusion"
    remote_dir = root_dir / "hybrid_real"
    local_dir.mkdir(parents=True)
    remote_dir.mkdir(parents=True)

    _write_case_record(
        local_dir / "fusion_case.json",
        name="fusion_case",
        model_path="/models/real",
        preset="research",
        input_len=512,
        output_len=128,
        cuda_available=True,
        gpu_count=1,
        request_metrics=[{"request_id": "req-0", "prompt_tokens": 512}],
    )
    _write_case_record(
        remote_dir / "hybrid_case.json",
        name="hybrid_case",
        model_path=".ci_tiny_model",
        preset="remote_hybrid",
        input_len=128,
        output_len=32,
        remote_kv_endpoint="mock://kv",
        cuda_available=False,
        gpu_count=0,
        request_metrics=[{"request_id": "req-0", "prompt_tokens": 128}],
    )

    summary = summarize_evidence_maturity(root_dir)
    markdown = render_evidence_maturity_markdown(summary)
    outputs = write_evidence_maturity_report(root_dir, output_dir=root_dir / "report")

    assert summary["case_count"] == 2
    assert summary["status_counts"]["looks_closed"] == 1
    assert summary["status_counts"]["mock_self_proven"] == 1
    assert "Evidence Maturity Report" in markdown
    assert "mock_self_proven" in markdown
    assert "Prompt Max" in markdown
    assert outputs["summary_json"].exists()
    assert outputs["markdown"].exists()
