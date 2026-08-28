# SPDX-License-Identifier: Apache-2.0
"""Tests for the benchmark evidence report CLI wrapper."""

from __future__ import annotations

import json

from routeinfra.examples.evidence_report import main


def test_evidence_report_cli_generates_outputs(tmp_path, monkeypatch, capsys):
    root_dir = tmp_path / "smoke"
    case_dir = root_dir / "fusion"
    case_dir.mkdir(parents=True)
    (case_dir / "fusion_case.json").write_text(
        json.dumps(
            {
                "schema_version": "2.0",
                "case": {
                    "name": "fusion_case",
                    "framework": "fusion_infer",
                    "preset": "research",
                    "cache_policy": "local_paged",
                    "model_path": ".ci_tiny_model",
                    "remote_kv_endpoint": None,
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
                "metrics": {
                    "tokens_per_second": 80.0,
                },
                "result_metadata": {},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    output_dir = tmp_path / "report"

    monkeypatch.setattr(
        "sys.argv",
        [
            "routeinfra-evidence-report",
            str(root_dir),
            "--output-dir",
            str(output_dir),
            "--report-name",
            "evidence",
        ],
    )

    exit_code = main()
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "evidence.summary.json" in captured.out
    assert (output_dir / "evidence.summary.json").exists()
    assert (output_dir / "evidence.md").exists()
