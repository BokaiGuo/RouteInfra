# SPDX-License-Identifier: Apache-2.0
"""Tests for observability JSONL report helpers."""

from __future__ import annotations

import json

from routeinfra.observability import (
    load_jsonl_events,
    render_markdown_report,
    render_svg_plot,
    summarize_observability_events,
    write_observability_report,
)


def _write_jsonl(path):
    events = [
        {
            "timestamp": "2026-04-19T00:00:00Z",
            "event_index": 0,
            "event_type": "exporter_configured",
            "payload": {"path": str(path), "append": False},
        },
        {
            "timestamp": "2026-04-19T00:00:01Z",
            "event_index": 1,
            "event_type": "run_context",
            "payload": {
                "tool": "infer",
                "framework": "fusion_infer",
                "preset": "remote_hybrid",
                "config_profile": "remote_hybrid",
            },
        },
        {
            "timestamp": "2026-04-19T00:00:02Z",
            "event_index": 2,
            "event_type": "kv_metrics",
            "payload": {
                "match_latency_ms": 1.5,
                "matched_len": 32,
                "prefetch_latency_ms": 4.0,
                "prefetch_timeout": False,
                "effective_matched_len": 24,
            },
        },
        {
            "timestamp": "2026-04-19T00:00:03Z",
            "event_index": 3,
            "event_type": "request_metrics",
            "payload": {
                "request_id": "req-0",
                "admission_delay_ms": 2.0,
                "queue_latency_ms": 2.0,
                "run_latency_ms": 8.0,
                "latency_ms": 10.0,
                "prompt_tokens": 8,
                "completion_tokens": 4,
                "finish_reason": "stop",
                "scheduler_state": "finished",
                "matched_tokens": 32,
                "effective_cache_hit_tokens": 24,
                "prefetch_attempted": True,
                "prefetch_timeout": False,
            },
        },
        {
            "timestamp": "2026-04-19T00:00:04Z",
            "event_index": 4,
            "event_type": "infer_result",
            "payload": {
                "run_context": {
                    "tool": "infer",
                    "framework": "fusion_infer",
                    "preset": "remote_hybrid",
                    "config_profile": "remote_hybrid",
                },
                "request": {"request_id": "req-0"},
                "runtime": {"request_latency_ms": 10.0},
            },
        },
    ]
    path.write_text("\n".join(json.dumps(item, ensure_ascii=False) for item in events) + "\n", encoding="utf-8")


def test_observability_report_helpers(tmp_path):
    jsonl_path = tmp_path / "observability.jsonl"
    output_dir = tmp_path / "report"
    _write_jsonl(jsonl_path)

    events = load_jsonl_events(jsonl_path)
    summary = summarize_observability_events(events, source_path=str(jsonl_path))
    markdown = render_markdown_report(summary)
    svg = render_svg_plot(summary)
    outputs = write_observability_report(jsonl_path, output_dir=output_dir)

    assert summary["run_context"]["tool"] == "infer"
    assert summary["request_summary"]["request_count"] == 1
    assert summary["kv_summary"]["avg_matched_len"] == 32.0
    assert "## Request Summary" in markdown
    assert "<svg" in svg
    assert outputs["summary_json"].exists()
    assert outputs["markdown"].exists()
    assert outputs["svg_plot"].exists()
