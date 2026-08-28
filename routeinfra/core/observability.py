# SPDX-License-Identifier: Apache-2.0
"""请求与 KV 缓存指标、日志（原 observability 合并）。"""

import json
import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from routeinfra.core.runtime_metrics import RequestRunMetrics

logger = logging.getLogger("fusion.inference")

_exporter: Optional["JsonlObservabilityExporter"] = None
_state_local = threading.local()


@dataclass
class ObservabilityState:
    kv_match_latency_ms: float = 0.0
    kv_matched_len: int = 0
    kv_prefetch_latency_ms: float = 0.0
    kv_prefetch_timeout_count: int = 0
    request_latency_ms: float = 0.0
    prefill_latency_ms: float = 0.0
    decode_latency_ms: float = 0.0
    engine_queue_depth: int = 0
    tokens_per_second: float = 0.0
    last_request_metrics: Dict[str, Any] = field(default_factory=dict)
    run_context: Dict[str, Any] = field(default_factory=dict)


def _state() -> ObservabilityState:
    state = getattr(_state_local, "state", None)
    if state is None:
        state = ObservabilityState()
        _state_local.state = state
    return state


class JsonlObservabilityExporter:
    """Minimal JSONL exporter for run-level observability events."""

    def __init__(self, output_path: str, *, append: bool = False) -> None:
        self.path = Path(output_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._event_index = 0
        if not append:
            self.path.write_text("", encoding="utf-8")

    def emit(self, event_type: str, payload: Dict[str, Any]) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_index": self._event_index,
            "event_type": event_type,
            "payload": payload,
        }
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.write("\n")
            self._event_index += 1


def reset_observability() -> None:
    _state_local.state = ObservabilityState()


def _emit_event(event_type: str, payload: Dict[str, Any]) -> None:
    if _exporter is None:
        return
    state = _state()
    enriched_payload = dict(payload)
    if state.run_context and event_type != "run_context":
        enriched_payload.setdefault("run_context", dict(state.run_context))
    _exporter.emit(event_type, enriched_payload)


def configure_jsonl_exporter(output_path: Optional[str], *, append: bool = False) -> None:
    global _exporter
    if not output_path:
        _exporter = None
        return
    _exporter = JsonlObservabilityExporter(output_path, append=append)
    _emit_event(
        "exporter_configured",
        {
            "path": str(Path(output_path)),
            "append": append,
        },
    )


def export_observability_snapshot(event_type: str = "snapshot") -> Dict[str, Any]:
    snapshot = snapshot_observability()
    _emit_event(event_type, snapshot)
    return snapshot


def close_observability_exporter() -> None:
    global _exporter
    if _exporter is None:
        return
    _emit_event("exporter_closed", {"path": str(_exporter.path)})
    _exporter = None


def record_run_context(**kwargs: Any) -> None:
    state = _state()
    state.run_context = {key: value for key, value in kwargs.items() if value is not None}
    _emit_event("run_context", dict(state.run_context))


def record_request_metrics(
    request_metrics: Optional[RequestRunMetrics] = None,
    request_id: str = "",
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    finish_reason: str = "stop",
    request_latency_ms: float = 0.0,
    prefill_latency_ms: float = 0.0,
    decode_latency_ms: float = 0.0,
    **kwargs,
) -> None:
    state = _state()
    if request_metrics is not None:
        payload = request_metrics.to_dict()
        request_latency_ms = float(payload.get("latency_ms") or 0.0)
        prefill_latency_ms = float(payload.get("queue_latency_ms") or 0.0)
        decode_latency_ms = float(payload.get("run_latency_ms") or 0.0)
    else:
        payload = {
            "request_id": request_id,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "finish_reason": finish_reason,
            "latency_ms": request_latency_ms,
            "queue_latency_ms": prefill_latency_ms,
            "run_latency_ms": decode_latency_ms,
            **kwargs,
        }
    state.request_latency_ms = request_latency_ms
    state.prefill_latency_ms = prefill_latency_ms
    state.decode_latency_ms = decode_latency_ms
    state.last_request_metrics = payload
    _emit_event("request_metrics", dict(payload))


def record_kv_metrics(
    match_latency_ms: float = 0,
    matched_len: int = 0,
    prefetch_latency_ms: float = 0,
    prefetch_timeout: bool = False,
    effective_matched_len: int = 0,
) -> None:
    state = _state()
    state.kv_match_latency_ms = match_latency_ms
    state.kv_matched_len = matched_len
    state.kv_prefetch_latency_ms = prefetch_latency_ms
    if prefetch_timeout:
        state.kv_prefetch_timeout_count += 1
    _emit_event(
        "kv_metrics",
        {
            "match_latency_ms": match_latency_ms,
            "matched_len": matched_len,
            "prefetch_latency_ms": prefetch_latency_ms,
            "prefetch_timeout": prefetch_timeout,
            "effective_matched_len": effective_matched_len,
            "prefetch_timeout_count": state.kv_prefetch_timeout_count,
        },
    )


def snapshot_observability() -> Dict[str, Any]:
    state = _state()
    return {
        "run_context": dict(state.run_context),
        "kv": {
            "match_latency_ms": state.kv_match_latency_ms,
            "matched_len": state.kv_matched_len,
            "prefetch_latency_ms": state.kv_prefetch_latency_ms,
            "prefetch_timeout_count": state.kv_prefetch_timeout_count,
        },
        "request": dict(state.last_request_metrics),
        "runtime": {
            "request_latency_ms": state.request_latency_ms,
            "prefill_latency_ms": state.prefill_latency_ms,
            "decode_latency_ms": state.decode_latency_ms,
            "engine_queue_depth": state.engine_queue_depth,
            "tokens_per_second": state.tokens_per_second,
        },
    }


def log_request_complete(
    request_id: str,
    total_latency_ms: float = 0,
    prompt_length: int = 0,
    completion_length: int = 0,
    finish_reason: str = "stop",
    error: Optional[str] = None,
    **kwargs,
) -> None:
    data = {"request_id": request_id, "total_latency_ms": total_latency_ms, "prompt_length": prompt_length, "completion_length": completion_length, "finish_reason": finish_reason}
    if error:
        data["error"] = error
    data.update(kwargs)
    logger.info(json.dumps(data, ensure_ascii=False))
