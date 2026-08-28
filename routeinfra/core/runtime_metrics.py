# SPDX-License-Identifier: Apache-2.0
"""Runtime telemetry objects shared by serving and benchmark paths."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional


@dataclass
class RequestRunMetrics:
    """Per-request runtime metrics for serving and benchmark analysis."""

    request_id: str
    admission_delay_ms: float = 0.0
    queue_latency_ms: float = 0.0
    ttft_ms: Optional[float] = None
    tpot_ms: Optional[float] = None
    run_latency_ms: float = 0.0
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = "stop"
    cache_hit_tokens: int = 0
    scheduler_state: str = "unknown"
    matched_tokens: int = 0
    effective_cache_hit_tokens: int = 0
    prefetch_attempted: bool = False
    prefetch_timeout: bool = False
    scheduler_state_reason: str = ""
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def percentile(values: Iterable[float], p: float) -> Optional[float]:
    """Return the linear-interpolated percentile for a numeric iterable."""
    data = sorted(float(v) for v in values)
    if not data:
        return None
    if p <= 0:
        return data[0]
    if p >= 100:
        return data[-1]
    rank = (len(data) - 1) * (p / 100.0)
    lower = int(rank)
    upper = min(lower + 1, len(data) - 1)
    weight = rank - lower
    return data[lower] * (1.0 - weight) + data[upper] * weight


def summarize_request_metrics(
    metrics: Iterable[RequestRunMetrics],
) -> Dict[str, Optional[float]]:
    """Aggregate request metrics for benchmark summaries."""
    items: List[RequestRunMetrics] = list(metrics)
    admission_delays = [m.admission_delay_ms for m in items if m.admission_delay_ms >= 0]
    latencies = [m.latency_ms for m in items if m.latency_ms > 0]
    run_latencies = [m.run_latency_ms for m in items if m.run_latency_ms >= 0]
    ttfts = [m.ttft_ms for m in items if m.ttft_ms is not None]
    tpots = [m.tpot_ms for m in items if m.tpot_ms is not None]
    request_count = len(items)
    total_cache_hit_tokens = sum(max(0, m.cache_hit_tokens) for m in items)
    total_matched_tokens = sum(max(0, m.matched_tokens) for m in items)
    total_effective_cache_hit_tokens = sum(
        max(0, m.effective_cache_hit_tokens) for m in items
    )
    prefetch_attempt_count = sum(1 for m in items if m.prefetch_attempted)
    prefetch_timeout_count = sum(1 for m in items if m.prefetch_timeout)
    return {
        "request_count": request_count,
        "p50_admission_delay_ms": percentile(admission_delays, 50),
        "p95_admission_delay_ms": percentile(admission_delays, 95),
        "p99_admission_delay_ms": percentile(admission_delays, 99),
        "p50_latency_ms": percentile(latencies, 50),
        "p95_latency_ms": percentile(latencies, 95),
        "p99_latency_ms": percentile(latencies, 99),
        "p50_run_latency_ms": percentile(run_latencies, 50),
        "p95_run_latency_ms": percentile(run_latencies, 95),
        "p99_run_latency_ms": percentile(run_latencies, 99),
        "p50_ttft_ms": percentile(ttfts, 50),
        "p95_ttft_ms": percentile(ttfts, 95),
        "p99_ttft_ms": percentile(ttfts, 99),
        "p50_tpot_ms": percentile(tpots, 50),
        "p95_tpot_ms": percentile(tpots, 95),
        "p99_tpot_ms": percentile(tpots, 99),
        "total_cache_hit_tokens": total_cache_hit_tokens,
        "total_matched_tokens": total_matched_tokens,
        "total_effective_cache_hit_tokens": total_effective_cache_hit_tokens,
        "avg_cache_hit_tokens": (
            total_cache_hit_tokens / request_count if request_count else 0.0
        ),
        "avg_matched_tokens": (
            total_matched_tokens / request_count if request_count else 0.0
        ),
        "avg_effective_cache_hit_tokens": (
            total_effective_cache_hit_tokens / request_count
            if request_count
            else 0.0
        ),
        "prefetch_attempt_count": prefetch_attempt_count,
        "prefetch_timeout_count": prefetch_timeout_count,
        "prefetch_timeout_ratio": (
            prefetch_timeout_count / prefetch_attempt_count
            if prefetch_attempt_count
            else 0.0
        ),
        "finished_requests": sum(1 for m in items if m.scheduler_state == "finished"),
        "cancelled_requests": sum(1 for m in items if m.scheduler_state == "cancelled"),
        "rejected_requests": sum(1 for m in items if m.scheduler_state == "rejected"),
        "timed_out_requests": sum(1 for m in items if m.scheduler_state == "timed_out"),
        "failed_requests": sum(1 for m in items if m.scheduler_state == "failed"),
    }
