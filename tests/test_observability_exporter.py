# SPDX-License-Identifier: Apache-2.0
"""Tests for the JSONL observability exporter."""

from __future__ import annotations

import json
import threading

from routeinfra.core.observability import (
    close_observability_exporter,
    configure_jsonl_exporter,
    export_observability_snapshot,
    record_kv_metrics,
    record_request_metrics,
    record_run_context,
    reset_observability,
)
from routeinfra.core.runtime_metrics import RequestRunMetrics


def test_jsonl_observability_exporter_writes_event_stream(tmp_path):
    output_path = tmp_path / "observability.jsonl"

    reset_observability()
    configure_jsonl_exporter(str(output_path))
    record_run_context(tool="infer", profile="research")
    record_kv_metrics(
        match_latency_ms=1.5,
        matched_len=16,
        prefetch_latency_ms=3.0,
        prefetch_timeout=True,
        effective_matched_len=12,
    )
    record_request_metrics(
        request_metrics=RequestRunMetrics(
            request_id="req-0",
            prompt_tokens=8,
            completion_tokens=4,
            latency_ms=10.0,
            queue_latency_ms=2.0,
            run_latency_ms=8.0,
            finish_reason="stop",
        )
    )
    snapshot = export_observability_snapshot("infer_result")
    close_observability_exporter()

    lines = output_path.read_text(encoding="utf-8").splitlines()
    events = [json.loads(line) for line in lines]
    assert [event["event_type"] for event in events] == [
        "exporter_configured",
        "run_context",
        "kv_metrics",
        "request_metrics",
        "infer_result",
        "exporter_closed",
    ]
    assert events[2]["payload"]["matched_len"] == 16
    assert events[3]["payload"]["request_id"] == "req-0"
    assert events[3]["payload"]["run_context"]["tool"] == "infer"
    assert events[4]["payload"]["runtime"]["request_latency_ms"] == 10.0
    assert snapshot["request"]["request_id"] == "req-0"


def test_observability_state_is_thread_local():
    reset_observability()
    record_run_context(tool="main")

    worker_snapshot = {}

    def _worker() -> None:
        reset_observability()
        record_run_context(tool="worker")
        worker_snapshot.update(export_observability_snapshot("worker_snapshot"))

    thread = threading.Thread(target=_worker)
    thread.start()
    thread.join()

    main_snapshot = export_observability_snapshot("main_snapshot")

    assert worker_snapshot["run_context"]["tool"] == "worker"
    assert main_snapshot["run_context"]["tool"] == "main"
