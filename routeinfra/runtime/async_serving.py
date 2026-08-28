# SPDX-License-Identifier: Apache-2.0
"""Async serving API with request handles and live cancel support."""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional

from routeinfra.core.data import InferenceRequest
from routeinfra.core.runtime_metrics import RequestRunMetrics
from routeinfra.runtime.serving import (
    ServingQueueManager,
    ServingRequestContext,
    ServingRequestState,
)


@dataclass
class AsyncRequestResult:
    """Completed async serving result."""

    request_id: str
    state: str
    output_text: str
    finish_reason: str
    metrics: Optional[RequestRunMetrics] = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AsyncRequestEvent:
    """Streaming event emitted during request execution."""

    request_id: str
    event_type: str
    state: str
    output_text: str = ""
    delta_text: str = ""
    token_id: Optional[int] = None
    token_index: int = 0
    finish_reason: str = ""
    error: Optional[str] = None
    metrics: Optional[RequestRunMetrics] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_terminal(self) -> bool:
        return self.event_type in {"finished", "cancelled", "timed_out", "rejected", "failed"}


class AsyncRequestHandle:
    """Client-facing handle for a live async request."""

    def __init__(self, server: "AsyncFusionInferServer", request_id: str):
        self._server = server
        self.request_id = request_id

    def cancel(self) -> bool:
        return self._server.cancel(self.request_id)

    def done(self) -> bool:
        return self.state() in {state.value for state in self._server.queue.terminal_states()}

    def state(self) -> str:
        context = self._server.get_context(self.request_id)
        return context.state.value if context is not None else "unknown"

    def result(self, timeout: Optional[float] = None) -> AsyncRequestResult:
        return self._server.wait_for_result(self.request_id, timeout=timeout)

    def poll(self) -> Optional[AsyncRequestResult]:
        return self._server.get_result(self.request_id)

    def metrics(self) -> Optional[RequestRunMetrics]:
        context = self._server.get_context(self.request_id)
        return context.to_request_metrics() if context is not None else None

    def output_text(self) -> str:
        context = self._server.get_context(self.request_id)
        return context.output_text if context is not None else ""

    def events(self, timeout: Optional[float] = None) -> Iterator[AsyncRequestEvent]:
        cursor = 0
        deadline = None if timeout is None else time.perf_counter() + max(0.0, timeout)
        while True:
            remaining = None if deadline is None else max(0.0, deadline - time.perf_counter())
            event = self._server.wait_for_event(self.request_id, cursor=cursor, timeout=remaining)
            cursor += 1
            yield event
            if event.is_terminal:
                return

    async def aresult(self, timeout: Optional[float] = None) -> AsyncRequestResult:
        deadline = None if timeout is None else time.perf_counter() + max(0.0, timeout)
        while True:
            result = self.poll()
            if result is not None:
                return result
            remaining = None if deadline is None else deadline - time.perf_counter()
            if remaining is not None and remaining <= 0:
                raise TimeoutError(f"等待请求结果超时: {self.request_id}")
            await asyncio.sleep(
                self._server.poll_interval_s if remaining is None else min(self._server.poll_interval_s, remaining)
            )

    async def acancel(self) -> bool:
        return self.cancel()

    async def aevents(self, timeout: Optional[float] = None) -> AsyncIterator[AsyncRequestEvent]:
        cursor = 0
        deadline = None if timeout is None else time.perf_counter() + max(0.0, timeout)
        while True:
            event = self._server.get_event(self.request_id, cursor=cursor)
            if event is not None:
                cursor += 1
                yield event
                if event.is_terminal:
                    return
                continue
            remaining = None if deadline is None else deadline - time.perf_counter()
            if remaining is not None and remaining <= 0:
                raise TimeoutError(f"等待请求事件超时: {self.request_id}")
            await asyncio.sleep(
                self._server.poll_interval_s if remaining is None else min(self._server.poll_interval_s, remaining)
            )


class AsyncFusionInferServer:
    """Background worker around FusionInferEngine for async request handles."""

    def __init__(
        self,
        engine: Any,
        poll_interval_s: float = 0.01,
        manage_engine_lifecycle: bool = True,
    ) -> None:
        self.engine = engine
        self.poll_interval_s = poll_interval_s
        self.manage_engine_lifecycle = manage_engine_lifecycle
        extra = getattr(self.engine.config, "extra", None) or {}
        max_queue_size = int(
            extra.get(
                "hybrid_max_queue_size",
                extra.get("max_queue_size", max(1, getattr(self.engine.config, "batch_size", 1) or 1)),
            )
        )
        self.queue = ServingQueueManager(max_queue_size=max_queue_size)
        self._condition = threading.Condition()
        self._events: Dict[str, List[AsyncRequestEvent]] = {}
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._request_counter = 0

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_event.clear()
        if self.manage_engine_lifecycle and self.engine._engine is None:
            self.engine.setup()
        self._thread = threading.Thread(
            target=self._worker_loop,
            name="fusion_async_server",
            daemon=True,
        )
        self._thread.start()

    def close(self, wait: bool = True) -> None:
        self._stop_event.set()
        for context in self.queue.cancel_pending(reason="server_stopped", now=time.perf_counter()):
            self._emit_terminal_event(context)
        with self._condition:
            self._condition.notify_all()
        if wait and self._thread is not None:
            self._thread.join(timeout=5.0)
        self._thread = None
        if self.manage_engine_lifecycle:
            self.engine.teardown()

    def submit(self, request: InferenceRequest) -> AsyncRequestHandle:
        if self._thread is None:
            self.start()
        if not request.request_id:
            request.request_id = f"async-{self._request_counter:05d}"
            self._request_counter += 1
        self.queue.enqueue_many([request], enqueue_ts=time.perf_counter())
        with self._condition:
            self._events.setdefault(request.request_id, [])
        context = self.get_context(request.request_id)
        if context is not None and context.state in self.queue.terminal_states():
            self._emit_terminal_event(context)
        with self._condition:
            self._condition.notify_all()
        return AsyncRequestHandle(self, request.request_id)

    def cancel(self, request_id: str) -> bool:
        cancelled = self.queue.cancel(request_id, reason="cancel_requested", now=time.perf_counter())
        context = self.get_context(request_id)
        if cancelled and context is not None and context.state in self.queue.terminal_states():
            self._emit_terminal_event(context)
        if cancelled:
            with self._condition:
                self._condition.notify_all()
        return cancelled

    def get_context(self, request_id: str) -> Optional[ServingRequestContext]:
        return self.queue.get_context(request_id)

    def get_result(self, request_id: str) -> Optional[AsyncRequestResult]:
        context = self.get_context(request_id)
        if context is None or context.state not in self.queue.terminal_states():
            return None
        return AsyncRequestResult(
            request_id=request_id,
            state=context.state.value,
            output_text=context.output_text,
            finish_reason=context.finish_reason,
            metrics=context.to_request_metrics(),
            error=context.error,
            metadata=dict(context.result_metadata),
        )

    def get_event(
        self,
        request_id: str,
        cursor: int,
    ) -> Optional[AsyncRequestEvent]:
        with self._condition:
            events = list(self._events.get(request_id, []))
        if cursor < len(events):
            return events[cursor]
        context = self.get_context(request_id)
        if context is None:
            return None
        if context.state in self.queue.terminal_states():
            self._emit_terminal_event(context)
            with self._condition:
                events = list(self._events.get(request_id, []))
            if cursor < len(events):
                return events[cursor]
        return None

    def wait_for_result(
        self,
        request_id: str,
        timeout: Optional[float] = None,
    ) -> AsyncRequestResult:
        deadline = None if timeout is None else time.perf_counter() + max(0.0, timeout)
        while True:
            result = self.get_result(request_id)
            if result is not None:
                return result
            remaining = None if deadline is None else deadline - time.perf_counter()
            if remaining is not None and remaining <= 0:
                raise TimeoutError(f"等待请求结果超时: {request_id}")
            wait_timeout = self.poll_interval_s if remaining is None else min(self.poll_interval_s, remaining)
            with self._condition:
                self._condition.wait(timeout=wait_timeout)

    def wait_for_event(
        self,
        request_id: str,
        cursor: int,
        timeout: Optional[float] = None,
    ) -> AsyncRequestEvent:
        deadline = None if timeout is None else time.perf_counter() + max(0.0, timeout)
        while True:
            with self._condition:
                events = list(self._events.get(request_id, []))
            if cursor < len(events):
                return events[cursor]
            context = self.get_context(request_id)
            if context is None:
                raise KeyError(f"请求不存在: {request_id}")
            if context.state in self.queue.terminal_states():
                self._emit_terminal_event(context)
                continue
            remaining = None if deadline is None else deadline - time.perf_counter()
            if remaining is not None and remaining <= 0:
                raise TimeoutError(f"等待请求事件超时: {request_id}")
            wait_timeout = self.poll_interval_s if remaining is None else min(self.poll_interval_s, remaining)
            with self._condition:
                self._condition.wait(timeout=wait_timeout)

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            admitted = []
            with self._condition:
                while not self._stop_event.is_set() and not self.queue.has_pending():
                    self._condition.wait(timeout=self.poll_interval_s)
                if self._stop_event.is_set():
                    break
                admitted = self.queue.admit_next_batch(1, now=time.perf_counter())
            if not admitted:
                continue
            for context in admitted:
                if self._stop_event.is_set():
                    self.queue.mark_cancelled(context, reason="server_stopped", now=time.perf_counter())
                    self._emit_terminal_event(context)
                    continue
                self._run_context(context)
                with self._condition:
                    self._condition.notify_all()

    def _run_context(self, context: ServingRequestContext) -> None:
        now = time.perf_counter()
        if context.state == ServingRequestState.CANCELLED:
            self._emit_terminal_event(context)
            return
        metadata = context.request.metadata or {}
        if metadata.get("cancel_requested") or metadata.get("cancel") or metadata.get("cancelled"):
            self.queue.mark_cancelled(context, reason="cancelled_before_run", now=now)
            self._emit_terminal_event(context)
            return
        if context.timed_out(now):
            self.queue.mark_timed_out(context, reason="timeout_before_run", now=now)
            self._emit_terminal_event(context)
            return
        self.queue.mark_running(context, now=now)
        matched_tokens = 0
        scope = str(context.request.metadata.get("scope", "")) if context.request.metadata else ""
        if getattr(self.engine._engine, "kvstore", None) is not None:
            try:
                token_ids = self.engine._engine._tokenize(context.request.prompt)
                plan = self.engine._engine.kvstore.match(scope or "default", token_ids)
                matched_tokens = plan.matched_len
            except Exception:
                matched_tokens = 0

        def should_abort() -> Optional[str]:
            ctx = self.queue.get_context(context.request_id)
            if ctx is None:
                return "cancelled"
            now_inner = time.perf_counter()
            if ctx.timed_out(now_inner):
                return "timed_out"
            metadata = ctx.request.metadata or {}
            if metadata.get("cancel_requested") or metadata.get("cancel") or metadata.get("cancelled"):
                return "cancelled"
            if self._stop_event.is_set():
                return "cancelled"
            return None

        def on_first_token() -> None:
            self.queue.mark_first_token(context, now=time.perf_counter())
            with self._condition:
                self._condition.notify_all()

        def on_token(token_id: int, token_index: int, delta_text: str, output_text: str) -> None:
            self.queue.update_output_text(context, output_text)
            self._append_event(
                AsyncRequestEvent(
                    request_id=context.request_id,
                    event_type="token",
                    state=context.state.value,
                    output_text=output_text,
                    delta_text=delta_text,
                    token_id=token_id,
                    token_index=token_index,
                )
            )

        sampling = {
            "temperature": self.engine.config.temperature or 0.7,
            "top_p": self.engine.config.top_p or 0.9,
            "max_tokens": min(context.request.output_len, self.engine.config.max_new_tokens or 128),
        }
        sampling_overrides = {}
        if context.request.metadata:
            sampling_overrides = dict(context.request.metadata.get("sampling", {}) or {})
        if "temperature" in sampling_overrides:
            sampling["temperature"] = float(sampling_overrides["temperature"])
        if "top_p" in sampling_overrides:
            sampling["top_p"] = float(sampling_overrides["top_p"])
        if "max_tokens" in sampling_overrides:
            sampling["max_tokens"] = min(
                int(sampling_overrides["max_tokens"]),
                context.request.output_len,
            )
        try:
            result = self.engine._engine.generate_live(
                context.request.prompt,
                sampling,
                scope=scope or "default",
                should_abort=should_abort,
                on_first_token=on_first_token,
                on_token=on_token,
            )
        except Exception as exc:
            self.queue.mark_failed(context, exc, now=time.perf_counter())
            self._emit_terminal_event(context)
            return

        finish_ts = time.perf_counter()
        if result.finish_reason == "cancelled":
            context.output_text = result.text
            context.result_metadata["finish_reason"] = result.finish_reason
            self.queue.mark_cancelled(context, reason="cancelled_live", now=finish_ts)
            self._emit_terminal_event(context)
            return
        if result.finish_reason == "timed_out":
            context.output_text = result.text
            context.result_metadata["finish_reason"] = result.finish_reason
            self.queue.mark_timed_out(context, reason="timed_out_live", now=finish_ts)
            self._emit_terminal_event(context)
            return

        self.queue.mark_finished(
            context,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            finish_reason=result.finish_reason,
            cache_hit_tokens=int(result.metadata.get("kv_effective_cache_hit_tokens", matched_tokens or 0)),
            matched_tokens=int(result.metadata.get("kv_matched_tokens", matched_tokens or 0)),
            prefetch_attempted=bool(result.metadata.get("kv_prefetch_attempted", matched_tokens > 0)),
            prefetch_timeout=bool(result.metadata.get("kv_prefetch_timeout", False)),
            output_text=result.text,
            result_metadata={"finish_reason": result.finish_reason, **result.metadata},
            now=finish_ts,
        )
        self._emit_terminal_event(context)

    def _append_event(self, event: AsyncRequestEvent) -> None:
        with self._condition:
            self._events.setdefault(event.request_id, []).append(event)
            self._condition.notify_all()

    def _emit_terminal_event(self, context: ServingRequestContext) -> None:
        event_type = context.state.value
        if event_type not in {"finished", "cancelled", "timed_out", "rejected", "failed"}:
            return
        with self._condition:
            events = self._events.setdefault(context.request_id, [])
            if events and events[-1].is_terminal:
                return
            events.append(
                AsyncRequestEvent(
                    request_id=context.request_id,
                    event_type=event_type,
                    state=context.state.value,
                    output_text=context.output_text,
                    finish_reason=context.finish_reason,
                    error=context.error,
                    metrics=context.to_request_metrics(),
                    metadata=dict(context.result_metadata),
                )
            )
            self._condition.notify_all()
