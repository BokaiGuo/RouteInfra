# SPDX-License-Identifier: Apache-2.0
"""JSONL observability report helpers."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from routeinfra.core.runtime_metrics import RequestRunMetrics, percentile, summarize_request_metrics


def load_jsonl_events(path: str | Path) -> List[Dict[str, Any]]:
    """Load newline-delimited observability events from disk."""
    events: List[Dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        events.append(json.loads(raw))
    return events


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _request_metrics_from_payload(payload: Dict[str, Any]) -> RequestRunMetrics:
    return RequestRunMetrics(
        request_id=str(payload.get("request_id") or ""),
        admission_delay_ms=_safe_float(payload.get("admission_delay_ms")) or 0.0,
        queue_latency_ms=_safe_float(payload.get("queue_latency_ms")) or 0.0,
        ttft_ms=_safe_float(payload.get("ttft_ms")),
        tpot_ms=_safe_float(payload.get("tpot_ms")),
        run_latency_ms=_safe_float(payload.get("run_latency_ms")) or 0.0,
        latency_ms=_safe_float(payload.get("latency_ms")) or 0.0,
        prompt_tokens=_safe_int(payload.get("prompt_tokens")),
        completion_tokens=_safe_int(payload.get("completion_tokens")),
        finish_reason=str(payload.get("finish_reason") or "stop"),
        cache_hit_tokens=_safe_int(payload.get("cache_hit_tokens")),
        scheduler_state=str(payload.get("scheduler_state") or "unknown"),
        matched_tokens=_safe_int(payload.get("matched_tokens")),
        effective_cache_hit_tokens=_safe_int(payload.get("effective_cache_hit_tokens")),
        prefetch_attempted=bool(payload.get("prefetch_attempted")),
        prefetch_timeout=bool(payload.get("prefetch_timeout")),
        scheduler_state_reason=str(payload.get("scheduler_state_reason") or ""),
        error=payload.get("error"),
    )


def summarize_observability_events(
    events: Iterable[Dict[str, Any]],
    *,
    source_path: str | None = None,
) -> Dict[str, Any]:
    """Aggregate JSONL observability events into a report-friendly summary."""
    items = list(events)
    event_counts = Counter(str(item.get("event_type") or "unknown") for item in items)
    run_context = {}
    request_metrics: List[RequestRunMetrics] = []
    kv_payloads: List[Dict[str, Any]] = []
    terminal_snapshots: List[Dict[str, Any]] = []

    for event in items:
        event_type = str(event.get("event_type") or "unknown")
        payload = event.get("payload") or {}
        if event_type == "run_context":
            run_context = dict(payload)
        elif event_type == "request_metrics":
            request_metrics.append(_request_metrics_from_payload(payload))
        elif event_type == "kv_metrics":
            kv_payloads.append(dict(payload))
        elif event_type.endswith("_result") or event_type == "snapshot":
            terminal_snapshots.append({"event_type": event_type, "payload": dict(payload)})

    request_summary = summarize_request_metrics(request_metrics)
    finish_reasons = Counter(metric.finish_reason for metric in request_metrics)
    scheduler_states = Counter(metric.scheduler_state for metric in request_metrics)

    match_latencies = [
        value
        for value in (_safe_float(payload.get("match_latency_ms")) for payload in kv_payloads)
        if value is not None
    ]
    prefetch_latencies = [
        value
        for value in (_safe_float(payload.get("prefetch_latency_ms")) for payload in kv_payloads)
        if value is not None
    ]
    matched_lengths = [_safe_int(payload.get("matched_len")) for payload in kv_payloads]
    effective_lengths = [_safe_int(payload.get("effective_matched_len")) for payload in kv_payloads]
    kv_summary = {
        "event_count": len(kv_payloads),
        "avg_match_latency_ms": (sum(match_latencies) / len(match_latencies)) if match_latencies else None,
        "p95_match_latency_ms": percentile(match_latencies, 95),
        "avg_prefetch_latency_ms": (sum(prefetch_latencies) / len(prefetch_latencies)) if prefetch_latencies else None,
        "p95_prefetch_latency_ms": percentile(prefetch_latencies, 95),
        "avg_matched_len": (sum(matched_lengths) / len(matched_lengths)) if matched_lengths else 0.0,
        "avg_effective_matched_len": (sum(effective_lengths) / len(effective_lengths)) if effective_lengths else 0.0,
        "prefetch_timeout_events": sum(1 for payload in kv_payloads if payload.get("prefetch_timeout")),
    }

    final_snapshot = terminal_snapshots[-1] if terminal_snapshots else None
    return {
        "source_path": source_path,
        "run_context": run_context,
        "event_counts": dict(sorted(event_counts.items())),
        "request_summary": request_summary,
        "finish_reasons": dict(sorted(finish_reasons.items())),
        "scheduler_states": dict(sorted(scheduler_states.items())),
        "kv_summary": kv_summary,
        "final_snapshot": final_snapshot,
    }


def _format_metric(value: Optional[float], *, suffix: str = "") -> str:
    if value is None:
        return "n/a"
    return f"{value:.2f}{suffix}"


def render_markdown_report(summary: Dict[str, Any]) -> str:
    """Render a compact markdown report from a summary dict."""
    run_context = summary.get("run_context") or {}
    request_summary = summary.get("request_summary") or {}
    kv_summary = summary.get("kv_summary") or {}
    lines = [
        "# Observability Report",
        "",
        "## Run Context",
        f"- source_path: `{summary.get('source_path') or 'n/a'}`",
        f"- tool: `{run_context.get('tool') or 'n/a'}`",
        f"- framework: `{run_context.get('framework') or 'n/a'}`",
        f"- preset: `{run_context.get('preset') or 'n/a'}`",
        f"- config_profile: `{run_context.get('config_profile') or 'n/a'}`",
        "",
        "## Request Summary",
        f"- request_count: `{request_summary.get('request_count', 0)}`",
        f"- p50 latency: `{_format_metric(request_summary.get('p50_latency_ms'), suffix=' ms')}`",
        f"- p95 latency: `{_format_metric(request_summary.get('p95_latency_ms'), suffix=' ms')}`",
        f"- p99 latency: `{_format_metric(request_summary.get('p99_latency_ms'), suffix=' ms')}`",
        f"- p50 admission delay: `{_format_metric(request_summary.get('p50_admission_delay_ms'), suffix=' ms')}`",
        f"- p50 run latency: `{_format_metric(request_summary.get('p50_run_latency_ms'), suffix=' ms')}`",
        f"- avg matched tokens: `{_format_metric(request_summary.get('avg_matched_tokens'))}`",
        f"- avg effective cache hit tokens: `{_format_metric(request_summary.get('avg_effective_cache_hit_tokens'))}`",
        f"- prefetch timeout ratio: `{_format_metric((request_summary.get('prefetch_timeout_ratio') or 0.0) * 100.0, suffix='%')}`",
        "",
        "## KV Summary",
        f"- kv event count: `{kv_summary.get('event_count', 0)}`",
        f"- avg match latency: `{_format_metric(kv_summary.get('avg_match_latency_ms'), suffix=' ms')}`",
        f"- p95 match latency: `{_format_metric(kv_summary.get('p95_match_latency_ms'), suffix=' ms')}`",
        f"- avg prefetch latency: `{_format_metric(kv_summary.get('avg_prefetch_latency_ms'), suffix=' ms')}`",
        f"- avg matched len: `{_format_metric(kv_summary.get('avg_matched_len'))}`",
        f"- avg effective matched len: `{_format_metric(kv_summary.get('avg_effective_matched_len'))}`",
        "",
        "## Event Counts",
    ]
    for event_type, count in sorted((summary.get("event_counts") or {}).items()):
        lines.append(f"- {event_type}: `{count}`")
    lines.append("")
    lines.append("## Scheduler States")
    for state, count in sorted((summary.get("scheduler_states") or {}).items()):
        lines.append(f"- {state}: `{count}`")
    lines.append("")
    lines.append("## Finish Reasons")
    for reason, count in sorted((summary.get("finish_reasons") or {}).items()):
        lines.append(f"- {reason}: `{count}`")
    lines.append("")
    return "\n".join(lines)


def render_svg_plot(summary: Dict[str, Any], *, title: str = "Observability Latency Snapshot") -> str:
    """Render a tiny self-contained SVG bar chart for the main latency metrics."""
    request_summary = summary.get("request_summary") or {}
    bars = [
        ("p50 latency", request_summary.get("p50_latency_ms") or 0.0, "#2f6fed"),
        ("p95 latency", request_summary.get("p95_latency_ms") or 0.0, "#5f8ef4"),
        ("p99 latency", request_summary.get("p99_latency_ms") or 0.0, "#9cb8fb"),
        ("p50 admission", request_summary.get("p50_admission_delay_ms") or 0.0, "#f28c28"),
        ("p50 run", request_summary.get("p50_run_latency_ms") or 0.0, "#2ca36b"),
    ]
    max_value = max((value for _, value, _ in bars), default=1.0) or 1.0
    width = 900
    height = 240
    left = 180
    top = 48
    row_height = 28
    chart_width = 620
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fcfcfd" />',
        f'<text x="{left}" y="28" font-size="18" font-family="monospace" fill="#1f2937">{title}</text>',
    ]
    for idx, (label, value, color) in enumerate(bars):
        y = top + idx * row_height
        bar_width = 0 if max_value <= 0 else (value / max_value) * chart_width
        lines.append(f'<text x="24" y="{y + 16}" font-size="13" font-family="monospace" fill="#374151">{label}</text>')
        lines.append(f'<rect x="{left}" y="{y}" width="{chart_width}" height="16" rx="4" fill="#e5e7eb" />')
        lines.append(f'<rect x="{left}" y="{y}" width="{bar_width:.2f}" height="16" rx="4" fill="{color}" />')
        lines.append(
            f'<text x="{left + chart_width + 12}" y="{y + 13}" font-size="12" font-family="monospace" fill="#111827">{value:.2f} ms</text>'
        )
    lines.append("</svg>")
    return "\n".join(lines)


def write_observability_report(
    input_path: str | Path,
    *,
    output_dir: str | Path,
    report_name: str = "observability_report",
) -> Dict[str, Path]:
    """Load JSONL events and write summary JSON, markdown, and SVG outputs."""
    source = Path(input_path)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    events = load_jsonl_events(source)
    summary = summarize_observability_events(events, source_path=str(source))

    summary_path = destination / f"{report_name}.summary.json"
    markdown_path = destination / f"{report_name}.md"
    svg_path = destination / f"{report_name}.svg"

    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(render_markdown_report(summary), encoding="utf-8")
    svg_path.write_text(
        render_svg_plot(summary, title=f"{source.name} latency snapshot"),
        encoding="utf-8",
    )
    return {
        "summary_json": summary_path,
        "markdown": markdown_path,
        "svg_plot": svg_path,
    }
