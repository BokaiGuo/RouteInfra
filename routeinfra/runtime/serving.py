# SPDX-License-Identifier: Apache-2.0
"""Shared serving primitives for queueing and lifecycle management."""

from __future__ import annotations

import time
import threading
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence

from routeinfra.core.data import InferenceRequest
from routeinfra.core.runtime_metrics import RequestRunMetrics


class ServingRequestState(str, Enum):
    """Lifecycle states for queued serving requests."""

    QUEUED = "queued"
    ADMITTED = "admitted"
    RUNNING = "running"
    FINISHED = "finished"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"
    REJECTED = "rejected"
    FAILED = "failed"


@dataclass
class ServingRequestContext:
    """Runtime state for one request in the serving queue."""

    request: InferenceRequest
    state: ServingRequestState
    enqueue_ts: float
    admitted_ts: Optional[float] = None
    start_ts: Optional[float] = None
    first_token_ts: Optional[float] = None
    finish_ts: Optional[float] = None
    finish_reason: str = "queued"
    error: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_hit_tokens: int = 0
    matched_tokens: int = 0
    effective_cache_hit_tokens: int = 0
    prefetch_attempted: bool = False
    prefetch_timeout: bool = False
    output_text: str = ""
    result_metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def request_id(self) -> str:
        return self.request.request_id or "unknown"

    @property
    def deadline_ts(self) -> Optional[float]:
        if self.request.timeout_s is None:
            return None
        return self.enqueue_ts + max(0.0, float(self.request.timeout_s))

    def timed_out(self, now: Optional[float] = None) -> bool:
        deadline = self.deadline_ts
        if deadline is None:
            return False
        return (now if now is not None else time.perf_counter()) >= deadline

    def to_request_metrics(self) -> RequestRunMetrics:
        finish_ts = self.finish_ts or self.start_ts or self.admitted_ts or self.enqueue_ts
        admitted_ts = self.admitted_ts or self.start_ts or finish_ts
        start_ts = self.start_ts or self.admitted_ts or self.enqueue_ts
        first_token_ts = self.first_token_ts or finish_ts
        latency_ms = max(0.0, (finish_ts - self.enqueue_ts) * 1000.0)
        queue_latency_ms = max(0.0, (start_ts - self.enqueue_ts) * 1000.0)
        admission_delay_ms = max(0.0, (admitted_ts - self.enqueue_ts) * 1000.0)
        ttft_ms = max(0.0, (first_token_ts - self.enqueue_ts) * 1000.0)
        run_latency_ms = max(0.0, (finish_ts - start_ts) * 1000.0)
        tpot_ms = None
        if self.completion_tokens > 1 and finish_ts >= first_token_ts:
            tpot_ms = (
                (finish_ts - first_token_ts) * 1000.0
                / max(1, self.completion_tokens - 1)
            )
        elif self.completion_tokens == 1:
            tpot_ms = 0.0
        return RequestRunMetrics(
            request_id=self.request_id,
            admission_delay_ms=admission_delay_ms,
            queue_latency_ms=queue_latency_ms,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            run_latency_ms=run_latency_ms,
            latency_ms=latency_ms,
            prompt_tokens=self.prompt_tokens or self.request.input_len,
            completion_tokens=self.completion_tokens,
            finish_reason=self.finish_reason,
            cache_hit_tokens=self.effective_cache_hit_tokens or self.cache_hit_tokens,
            scheduler_state=self.state.value,
            matched_tokens=self.matched_tokens,
            effective_cache_hit_tokens=self.effective_cache_hit_tokens or self.cache_hit_tokens,
            prefetch_attempted=self.prefetch_attempted,
            prefetch_timeout=self.prefetch_timeout,
            scheduler_state_reason=self.finish_reason,
            error=self.error,
        )


class ServingQueueManager:
    """Simple lifecycle manager with admission, rejection, cancel and timeout."""

    def __init__(self, max_queue_size: int = 64) -> None:
        self.max_queue_size = max_queue_size
        self._queue: Deque[ServingRequestContext] = deque()
        self._contexts: Dict[str, ServingRequestContext] = {}
        self._order: List[str] = []
        self._lock = threading.RLock()

    def enqueue_many(
        self,
        requests: Sequence[InferenceRequest],
        enqueue_ts: Optional[float] = None,
    ) -> None:
        now = enqueue_ts if enqueue_ts is not None else time.perf_counter()
        with self._lock:
            for idx, req in enumerate(requests):
                if not req.request_id:
                    req.request_id = f"serving-{idx:05d}"
                context = ServingRequestContext(
                    request=req,
                    state=ServingRequestState.QUEUED,
                    enqueue_ts=now,
                )
                if self._is_cancelled(req):
                    context.state = ServingRequestState.CANCELLED
                    context.finish_ts = now
                    context.finish_reason = "cancelled_before_admission"
                elif self.max_queue_size > 0 and len(self._queue) >= self.max_queue_size:
                    context.state = ServingRequestState.REJECTED
                    context.finish_ts = now
                    context.finish_reason = "backpressure_rejected"
                else:
                    self._queue.append(context)
                self._contexts[context.request_id] = context
                self._order.append(context.request_id)

    def admit_next_batch(
        self,
        batch_size: int,
        now: Optional[float] = None,
    ) -> List[ServingRequestContext]:
        admitted: List[ServingRequestContext] = []
        ts = now if now is not None else time.perf_counter()
        with self._lock:
            while self._queue and len(admitted) < batch_size:
                context = self._queue.popleft()
                if context.timed_out(ts):
                    context.state = ServingRequestState.TIMED_OUT
                    context.finish_ts = ts
                    context.finish_reason = "timeout_before_start"
                    continue
                if self._is_cancelled(context.request):
                    context.state = ServingRequestState.CANCELLED
                    context.finish_ts = ts
                    context.finish_reason = "cancelled_before_start"
                    continue
                context.state = ServingRequestState.ADMITTED
                context.admitted_ts = ts
                admitted.append(context)
        return admitted

    def mark_running(self, context: ServingRequestContext, now: Optional[float] = None) -> None:
        with self._lock:
            context.state = ServingRequestState.RUNNING
            context.start_ts = now if now is not None else time.perf_counter()

    def mark_first_token(
        self,
        context: ServingRequestContext,
        now: Optional[float] = None,
    ) -> None:
        with self._lock:
            if context.first_token_ts is None:
                context.first_token_ts = now if now is not None else time.perf_counter()

    def update_output_text(
        self,
        context: ServingRequestContext,
        output_text: str,
    ) -> None:
        with self._lock:
            context.output_text = output_text

    def mark_finished(
        self,
        context: ServingRequestContext,
        prompt_tokens: int,
        completion_tokens: int,
        finish_reason: str = "stop",
        cache_hit_tokens: int = 0,
        matched_tokens: Optional[int] = None,
        prefetch_attempted: bool = False,
        prefetch_timeout: bool = False,
        output_text: str = "",
        result_metadata: Optional[Dict[str, Any]] = None,
        now: Optional[float] = None,
    ) -> None:
        with self._lock:
            context.state = ServingRequestState.FINISHED
            context.prompt_tokens = prompt_tokens
            context.completion_tokens = completion_tokens
            context.cache_hit_tokens = cache_hit_tokens
            context.matched_tokens = cache_hit_tokens if matched_tokens is None else matched_tokens
            context.effective_cache_hit_tokens = cache_hit_tokens
            context.prefetch_attempted = prefetch_attempted
            context.prefetch_timeout = prefetch_timeout
            context.finish_reason = finish_reason
            context.finish_ts = now if now is not None else time.perf_counter()
            context.output_text = output_text
            if result_metadata:
                context.result_metadata.update(result_metadata)
            if completion_tokens > 0 and context.first_token_ts is None:
                context.first_token_ts = context.finish_ts

    def mark_cancelled(
        self,
        context: ServingRequestContext,
        reason: str = "cancelled",
        now: Optional[float] = None,
    ) -> None:
        with self._lock:
            context.state = ServingRequestState.CANCELLED
            context.finish_reason = reason
            context.finish_ts = now if now is not None else time.perf_counter()

    def mark_timed_out(
        self,
        context: ServingRequestContext,
        reason: str = "timeout",
        now: Optional[float] = None,
    ) -> None:
        with self._lock:
            context.state = ServingRequestState.TIMED_OUT
            context.finish_reason = reason
            context.finish_ts = now if now is not None else time.perf_counter()

    def mark_failed(
        self,
        context: ServingRequestContext,
        error: Exception,
        now: Optional[float] = None,
    ) -> None:
        with self._lock:
            context.state = ServingRequestState.FAILED
            context.finish_reason = "error"
            context.error = str(error)
            context.finish_ts = now if now is not None else time.perf_counter()

    def has_pending(self) -> bool:
        with self._lock:
            return bool(self._queue)

    def metrics(self) -> List[RequestRunMetrics]:
        with self._lock:
            return [
                self._contexts[request_id].to_request_metrics()
                for request_id in self._order
            ]

    def cancel(
        self,
        request_id: str,
        reason: str = "cancel_requested",
        now: Optional[float] = None,
    ) -> bool:
        with self._lock:
            context = self._contexts.get(request_id)
            if context is None:
                return False
            ts = now if now is not None else time.perf_counter()
            if context.state == ServingRequestState.QUEUED:
                self._queue = deque(item for item in self._queue if item.request_id != request_id)
                context.request.metadata = dict(context.request.metadata or {})
                context.request.metadata["cancel_requested"] = True
                context.state = ServingRequestState.CANCELLED
                context.finish_reason = reason
                context.finish_ts = ts
                return True
            if context.state in {ServingRequestState.ADMITTED, ServingRequestState.RUNNING}:
                context.request.metadata = dict(context.request.metadata or {})
                context.request.metadata["cancel_requested"] = True
                if context.state == ServingRequestState.ADMITTED:
                    context.state = ServingRequestState.CANCELLED
                    context.finish_reason = reason
                    context.finish_ts = ts
                return True
            return False

    def cancel_pending(
        self,
        reason: str = "server_stopped",
        now: Optional[float] = None,
    ) -> List[ServingRequestContext]:
        with self._lock:
            ts = now if now is not None else time.perf_counter()
            cancelled: List[ServingRequestContext] = []
            while self._queue:
                context = self._queue.popleft()
                context.request.metadata = dict(context.request.metadata or {})
                context.request.metadata["cancel_requested"] = True
                context.state = ServingRequestState.CANCELLED
                context.finish_reason = reason
                context.finish_ts = ts
                cancelled.append(context)
            return cancelled

    def get_context(self, request_id: str) -> Optional[ServingRequestContext]:
        with self._lock:
            return self._contexts.get(request_id)

    def terminal_states(self) -> set[ServingRequestState]:
        return {
            ServingRequestState.FINISHED,
            ServingRequestState.CANCELLED,
            ServingRequestState.TIMED_OUT,
            ServingRequestState.REJECTED,
            ServingRequestState.FAILED,
        }

    def _is_cancelled(self, request: InferenceRequest) -> bool:
        metadata = request.metadata or {}
        return bool(
            metadata.get("cancelled")
            or metadata.get("cancel_requested")
            or metadata.get("cancel")
        )
