# SPDX-License-Identifier: Apache-2.0
"""Tests for the observability report CLI wrapper."""

from __future__ import annotations

import json

from routeinfra.examples.observability_report import main


def test_observability_report_cli_generates_outputs(tmp_path, monkeypatch, capsys):
    jsonl_path = tmp_path / "observability.jsonl"
    jsonl_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "timestamp": "2026-04-19T00:00:00Z",
                        "event_index": 0,
                        "event_type": "run_context",
                        "payload": {
                            "tool": "infer",
                            "framework": "fusion_infer",
                            "preset": "research",
                            "config_profile": "research",
                        },
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2026-04-19T00:00:01Z",
                        "event_index": 1,
                        "event_type": "request_metrics",
                        "payload": {
                            "request_id": "req-0",
                            "latency_ms": 10.0,
                            "run_latency_ms": 8.0,
                            "admission_delay_ms": 2.0,
                            "prompt_tokens": 8,
                            "completion_tokens": 4,
                            "finish_reason": "stop",
                            "scheduler_state": "finished",
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "report"

    monkeypatch.setattr(
        "sys.argv",
        [
            "routeinfra-observability-report",
            str(jsonl_path),
            "--output-dir",
            str(output_dir),
            "--report-name",
            "smoke",
        ],
    )

    exit_code = main()
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "smoke.summary.json" in captured.out
    assert (output_dir / "smoke.summary.json").exists()
    assert (output_dir / "smoke.md").exists()
    assert (output_dir / "smoke.svg").exists()
