# SPDX-License-Identifier: Apache-2.0
"""FastAPI serving facade for the async serving runtime."""

from __future__ import annotations

import asyncio
import json
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any, Deque, Dict, Iterable, Mapping, Optional

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from routeinfra.core.data import InferenceRequest
from routeinfra.core.logging import setup_logger
from routeinfra.runtime import AsyncRequestEvent, AsyncRequestHandle, AsyncRequestResult
from routeinfra.runtime.serving import ServingRequestContext, ServingRequestState


class ServeRequestPayload(BaseModel):
    prompt: str
    input_len: Optional[int] = None
    output_len: int = 128
    request_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    priority: int = 0
    timeout_s: Optional[float] = None
    scope: Optional[str] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None


class ChatMessagePayload(BaseModel):
    role: str
    content: Any


class OpenAIChatCompletionsPayload(BaseModel):
    model: Optional[str] = None
    messages: list[ChatMessagePayload]
    stream: bool = False
    n: int = 1
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None
    stop: Optional[Any] = None
    stream_options: Dict[str, Any] = Field(default_factory=dict)
    response_format: Optional[Dict[str, Any]] = None
    service_tier: Optional[str] = None
    user: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class OpenAIResponsesPayload(BaseModel):
    model: Optional[str] = None
    input: Any
    instructions: Optional[str] = None
    stream: bool = False
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_output_tokens: Optional[int] = None
    user: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


@dataclass
class ServeGovernanceConfig:
    api_keys: list[str] = field(default_factory=list)
    default_tenant: str = "default"
    tenant_header: str = "x-tenant-id"
    rate_limit_rpm: Optional[int] = None
    enable_request_logging: bool = True
    enable_audit_logging: bool = False
    audit_log_dir: str = "logs/audit"
    service_name: str = "routeinfra.serve"
    log_to_file: bool = False
    log_to_console: bool = True


@dataclass(frozen=True)
class PrincipalRecord:
    token: str
    principal_id: str
    tenant_id: Optional[str] = None


@dataclass(frozen=True)
class CallerContext:
    principal_id: str
    tenant_id: str
    auth_mode: str
    client_host: str = ""
    user_agent: str = ""

    @property
    def rate_limit_key(self) -> str:
        return f"{self.tenant_id}:{self.principal_id}"


class InMemoryRateLimiter:
    """Per-principal sliding window limiter for serving request admission."""

    def __init__(self, limit_per_minute: int) -> None:
        self.limit_per_minute = max(1, int(limit_per_minute))
        self._lock = Lock()
        self._requests: Dict[str, Deque[float]] = defaultdict(deque)

    def check(self, key: str, now: Optional[float] = None) -> tuple[bool, int]:
        ts = now if now is not None else time.time()
        cutoff = ts - 60.0
        with self._lock:
            window = self._requests[key]
            while window and window[0] <= cutoff:
                window.popleft()
            if len(window) >= self.limit_per_minute:
                retry_after_s = max(1, int(60.0 - (ts - window[0])))
                return False, retry_after_s
            window.append(ts)
            return True, 0


@dataclass
class ServeSecurityState:
    config: ServeGovernanceConfig
    principals: Dict[str, PrincipalRecord]
    rate_limiter: Optional[InMemoryRateLimiter]

    @property
    def auth_enabled(self) -> bool:
        return bool(self.principals)


@dataclass
class TenantAuditLogger:
    base_dir: Path
    _lock: Lock = field(default_factory=Lock)

    def write_event(self, event: Dict[str, Any]) -> None:
        tenant_id = _sanitize_audit_component(str(event.get("tenant_id", "") or "default"))
        day = datetime.utcnow().strftime("%Y%m%d")
        target_dir = self.base_dir / tenant_id
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / f"audit_{day}.jsonl"
        line = json.dumps(event, ensure_ascii=False) + "\n"
        with self._lock:
            with target_path.open("a", encoding="utf-8") as handle:
                handle.write(line)


def _sanitize_audit_component(value: str) -> str:
    sanitized = "".join(
        char if (char.isalnum() or char in {"-", "_", "."}) else "_"
        for char in value.strip()
    )
    sanitized = sanitized.strip("._")
    return sanitized or "default"


def create_serving_app(
    engine: Any,
    *,
    default_request_timeout_s: Optional[float] = None,
    manage_engine_lifecycle: bool = True,
    governance: Optional[ServeGovernanceConfig] = None,
) -> FastAPI:
    """Create a FastAPI serving facade on top of AsyncFusionInferServer."""
    if not hasattr(engine, "create_async_server"):
        raise ValueError("当前引擎不支持 async serving facade")

    governance = governance or ServeGovernanceConfig()
    security_state = _build_security_state(governance)
    request_logger = _build_request_logger(governance)
    audit_logger = _build_audit_logger(governance)
    background_tasks: set[asyncio.Task[Any]] = set()
    async_server = engine.create_async_server(
        manage_engine_lifecycle=manage_engine_lifecycle,
    )
    model_name = _public_model_name(engine)

    def _start_runtime() -> None:
        async_server.start()

    def _stop_runtime() -> None:
        for task in list(background_tasks):
            task.cancel()
        async_server.close()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        _start_runtime()
        try:
            yield
        finally:
            _stop_runtime()

    app = FastAPI(
        title="RouteInfra Streaming Serving API",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.state.engine = engine
    app.state.async_server = async_server
    app.state.default_request_timeout_s = default_request_timeout_s
    app.state.start_runtime = _start_runtime
    app.state.stop_runtime = _stop_runtime
    app.state.security = security_state
    app.state.request_logger = request_logger
    app.state.audit_logger = audit_logger
    app.state.background_tasks = background_tasks

    @app.get("/healthz")
    def healthz() -> Dict[str, Any]:
        return {
            "status": "ok",
            "framework": getattr(engine, "engine_name", "unknown"),
            "model_path": getattr(engine.config, "model_path", ""),
            "batch_size": getattr(engine.config, "batch_size", 1),
            "max_queue_size": async_server.queue.max_queue_size,
            "auth_enabled": security_state.auth_enabled,
            "rate_limit_rpm": governance.rate_limit_rpm,
            "audit_logging_enabled": audit_logger is not None,
        }

    @app.get("/v1/info")
    async def runtime_info(request: Request) -> Dict[str, Any]:
        _authorize_http_request(request, security_state, rate_limited=False)
        config = engine.config
        return {
            "framework": getattr(engine, "engine_name", "unknown"),
            "model": model_name,
            "model_path": getattr(config, "model_path", ""),
            "batch_size": getattr(config, "batch_size", 1),
            "max_new_tokens": getattr(config, "max_new_tokens", 128),
            "temperature": getattr(config, "temperature", 0.0),
            "top_p": getattr(config, "top_p", 1.0),
            "device": getattr(config, "device", "auto"),
            "default_tenant": governance.default_tenant,
            "tenant_header": governance.tenant_header,
            "audit_log_dir": governance.audit_log_dir if governance.enable_audit_logging else None,
            "extra": dict(getattr(config, "extra", {}) or {}),
        }

    @app.get("/v1/models")
    async def list_models(request: Request) -> Dict[str, Any]:
        _authorize_http_request(request, security_state, rate_limited=False)
        created = int(time.time())
        return {
            "object": "list",
            "data": [
                {
                    "id": model_name,
                    "object": "model",
                    "created": created,
                    "owned_by": "routeinfra",
                }
            ],
        }

    @app.post("/v1/requests")
    async def submit_request(payload: ServeRequestPayload, request: Request) -> JSONResponse:
        caller = _authorize_http_request(request, security_state, rate_limited=True)
        handle, context = _submit_payload(
            payload,
            async_server,
            default_request_timeout_s,
            caller=caller,
            request_logger=request_logger,
            audit_logger=audit_logger,
            background_tasks=background_tasks,
            endpoint="/v1/requests",
            request_kind="native",
        )
        response = _submission_payload(context)
        status_code = _status_code_for_context(context)
        return JSONResponse(status_code=status_code, content=response)

    @app.post("/v1/requests/stream", response_model=None)
    async def submit_stream_request(
        payload: ServeRequestPayload,
        request: Request,
    ) -> Any:
        caller = _authorize_http_request(request, security_state, rate_limited=True)
        handle, context = _submit_payload(
            payload,
            async_server,
            default_request_timeout_s,
            caller=caller,
            request_logger=request_logger,
            audit_logger=audit_logger,
            background_tasks=background_tasks,
            endpoint="/v1/requests/stream",
            request_kind="native_stream",
        )
        if context.state in async_server.queue.terminal_states() and context.state != ServingRequestState.FINISHED:
            return JSONResponse(
                status_code=_status_code_for_context(context),
                content=_request_status_payload(context),
            )

        async def event_stream():
            yield _encode_sse("accepted", _submission_payload(context))
            if context.state in async_server.queue.terminal_states():
                return
            try:
                async for event in handle.aevents():
                    if await request.is_disconnected():
                        if not handle.done():
                            await handle.acancel()
                        break
                    yield _encode_sse(event.event_type, _event_payload(event))
            finally:
                if await request.is_disconnected() and not handle.done():
                    await handle.acancel()

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers=_sse_headers(),
        )

    @app.get("/v1/requests/{request_id}")
    async def get_request(request_id: str, request: Request) -> Dict[str, Any]:
        caller = _authorize_http_request(request, security_state, rate_limited=False)
        context = async_server.get_context(request_id)
        if context is None or not _context_visible_to_caller(context, caller):
            raise HTTPException(status_code=404, detail=f"请求不存在: {request_id}")
        return _request_status_payload(context)

    @app.post("/v1/requests/{request_id}/cancel")
    async def cancel_request(request_id: str, request: Request) -> Dict[str, Any]:
        caller = _authorize_http_request(request, security_state, rate_limited=False)
        context = async_server.get_context(request_id)
        if context is None or not _context_visible_to_caller(context, caller):
            raise HTTPException(status_code=404, detail=f"请求不存在: {request_id}")
        handle = AsyncRequestHandle(async_server, request_id)
        cancelled = await handle.acancel()
        updated = async_server.get_context(request_id) or context
        return {
            "request_id": request_id,
            "cancelled": cancelled,
            "state": updated.state.value,
            "finish_reason": updated.finish_reason,
        }

    @app.get("/v1/requests/{request_id}/events")
    async def stream_existing_request(
        request_id: str,
        request: Request,
    ) -> StreamingResponse:
        caller = _authorize_http_request(request, security_state, rate_limited=False)
        context = async_server.get_context(request_id)
        if context is None or not _context_visible_to_caller(context, caller):
            raise HTTPException(status_code=404, detail=f"请求不存在: {request_id}")
        handle = AsyncRequestHandle(async_server, request_id)

        async def event_stream():
            yield _encode_sse("accepted", _submission_payload(context))
            async for event in handle.aevents():
                if await request.is_disconnected():
                    break
                yield _encode_sse(event.event_type, _event_payload(event))

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers=_sse_headers(),
        )

    @app.post("/v1/chat/completions", response_model=None)
    async def openai_chat_completions(
        payload: OpenAIChatCompletionsPayload,
        request: Request,
    ) -> Any:
        try:
            caller = _authorize_http_request(request, security_state, rate_limited=True)
        except HTTPException as exc:
            return _openai_error_response_from_http_exception(exc)
        if payload.model and payload.model != model_name:
            return _openai_error_response(
                message=f"模型不存在: {payload.model}",
                status_code=404,
                error_type="invalid_request_error",
                code="model_not_found",
            )
        if payload.n != 1:
            return _openai_error_response(
                message="当前 research serving facade 仅支持 n=1",
                status_code=400,
                error_type="invalid_request_error",
                code="unsupported_value",
            )

        serve_payload = _chat_payload_to_serve_payload(payload)
        handle, context = _submit_payload(
            serve_payload,
            async_server,
            default_request_timeout_s,
            caller=caller,
            request_logger=request_logger,
            audit_logger=audit_logger,
            background_tasks=background_tasks,
            endpoint="/v1/chat/completions",
            request_kind="openai_chat",
        )
        completion_id = f"chatcmpl-{context.request_id}"
        created = int(time.time())

        if context.state == ServingRequestState.REJECTED:
            return _openai_error_response(
                message="请求队列已满",
                status_code=429,
                error_type="rate_limit_error",
                code="queue_rejected",
            )

        if payload.stream:
            return StreamingResponse(
                _openai_chat_stream(handle, completion_id, created, model_name),
                media_type="text/event-stream",
                headers=_sse_headers(),
            )

        result = await handle.aresult(timeout=_result_wait_timeout(default_request_timeout_s))
        final_context = async_server.get_context(context.request_id) or context
        if result.state != "finished":
            return _openai_error_response_for_result(result, final_context)
        return _openai_chat_completion_response(
            completion_id=completion_id,
            created=created,
            model_name=model_name,
            result=result,
            context=final_context,
        )

    @app.post("/v1/responses", response_model=None)
    async def openai_responses(
        payload: OpenAIResponsesPayload,
        request: Request,
    ) -> Any:
        try:
            caller = _authorize_http_request(request, security_state, rate_limited=True)
        except HTTPException as exc:
            return _openai_error_response_from_http_exception(exc)
        if payload.model and payload.model != model_name:
            return _openai_error_response(
                message=f"模型不存在: {payload.model}",
                status_code=404,
                error_type="invalid_request_error",
                code="model_not_found",
            )

        serve_payload = _responses_payload_to_serve_payload(payload)
        handle, context = _submit_payload(
            serve_payload,
            async_server,
            default_request_timeout_s,
            caller=caller,
            request_logger=request_logger,
            audit_logger=audit_logger,
            background_tasks=background_tasks,
            endpoint="/v1/responses",
            request_kind="openai_responses",
        )
        response_id = f"resp_{context.request_id}"
        created = int(time.time())

        if context.state == ServingRequestState.REJECTED:
            return _openai_error_response(
                message="请求队列已满",
                status_code=429,
                error_type="rate_limit_error",
                code="queue_rejected",
            )

        if payload.stream:
            return StreamingResponse(
                _openai_responses_stream(handle, response_id, created, model_name),
                media_type="text/event-stream",
                headers=_sse_headers(),
            )

        result = await handle.aresult(timeout=_result_wait_timeout(default_request_timeout_s))
        final_context = async_server.get_context(context.request_id) or context
        if result.state != "finished":
            return _openai_error_response_for_result(result, final_context)
        return _openai_responses_response(
            response_id=response_id,
            created=created,
            model_name=model_name,
            result=result,
            context=final_context,
        )

    @app.websocket("/v1/ws/requests")
    async def websocket_submit_request(websocket: WebSocket) -> None:
        await websocket.accept()
        handle: Optional[AsyncRequestHandle] = None
        caller = await _authorize_websocket(websocket, security_state, rate_limited=True)
        if caller is None:
            return
        try:
            payload = _validate_payload(await websocket.receive_json())
            handle, context = _submit_payload(
                payload,
                async_server,
                default_request_timeout_s,
                caller=caller,
                request_logger=request_logger,
                audit_logger=audit_logger,
                background_tasks=background_tasks,
                endpoint="/v1/ws/requests",
                request_kind="native_websocket",
            )
            await websocket.send_json({
                "event_type": "accepted",
                "payload": _submission_payload(context),
            })
            if context.state in async_server.queue.terminal_states():
                return
            await _stream_handle_to_websocket(websocket, handle)
        except WebSocketDisconnect:
            if handle is not None and not handle.done():
                await handle.acancel()
        except Exception as exc:
            with suppress(Exception):
                await websocket.send_json({"event_type": "error", "detail": str(exc)})
            with suppress(Exception):
                await websocket.close(code=1011)
            if handle is not None and not handle.done():
                await handle.acancel()

    @app.websocket("/v1/ws/requests/{request_id}")
    async def websocket_existing_request(websocket: WebSocket, request_id: str) -> None:
        await websocket.accept()
        caller = await _authorize_websocket(websocket, security_state, rate_limited=False)
        if caller is None:
            return
        context = async_server.get_context(request_id)
        if context is None or not _context_visible_to_caller(context, caller):
            await websocket.send_json({"event_type": "error", "detail": f"请求不存在: {request_id}"})
            await websocket.close(code=4404)
            return
        handle = AsyncRequestHandle(async_server, request_id)
        try:
            await websocket.send_json({
                "event_type": "accepted",
                "payload": _submission_payload(context),
            })
            if context.state in async_server.queue.terminal_states():
                return
            await _stream_handle_to_websocket(websocket, handle)
        except WebSocketDisconnect:
            if not handle.done():
                await handle.acancel()

    return app


async def _stream_handle_to_websocket(
    websocket: WebSocket,
    handle: AsyncRequestHandle,
) -> None:
    command_task = asyncio.create_task(_websocket_command_loop(websocket, handle))
    try:
        async for event in handle.aevents():
            await websocket.send_json(_event_envelope(event))
            if event.is_terminal:
                break
    finally:
        command_task.cancel()
        with suppress(asyncio.CancelledError, WebSocketDisconnect):
            await command_task


async def _websocket_command_loop(
    websocket: WebSocket,
    handle: AsyncRequestHandle,
) -> None:
    while True:
        message = await websocket.receive_json()
        action = str(message.get("action", "")).strip().lower()
        if action == "cancel":
            cancelled = await handle.acancel()
            await websocket.send_json({
                "event_type": "control",
                "payload": {
                    "request_id": handle.request_id,
                    "action": "cancel",
                    "accepted": cancelled,
                },
            })


def _submit_payload(
    payload: ServeRequestPayload,
    async_server: Any,
    default_request_timeout_s: Optional[float],
    *,
    caller: Optional[CallerContext] = None,
    request_logger: Any = None,
    audit_logger: Optional[TenantAuditLogger] = None,
    background_tasks: Optional[set[asyncio.Task[Any]]] = None,
    endpoint: str = "",
    request_kind: str = "native",
) -> tuple[AsyncRequestHandle, ServingRequestContext]:
    inference_request = _build_inference_request(
        payload,
        default_request_timeout_s,
        caller=caller,
        request_kind=request_kind,
    )
    handle = async_server.submit(inference_request)
    context = async_server.get_context(handle.request_id)
    if context is None:
        raise RuntimeError("请求已提交，但未找到上下文")
    _log_submission(
        request_logger,
        audit_logger=audit_logger,
        endpoint=endpoint,
        context=context,
        caller=caller,
        request_kind=request_kind,
    )
    if (request_logger is not None or audit_logger is not None) and background_tasks is not None:
        task = asyncio.create_task(
            _log_completion(
                request_logger,
                handle,
                context,
                audit_logger=audit_logger,
                endpoint=endpoint,
                caller=caller,
                request_kind=request_kind,
            )
        )
        background_tasks.add(task)
        task.add_done_callback(background_tasks.discard)
    return handle, context


def _build_inference_request(
    payload: ServeRequestPayload,
    default_request_timeout_s: Optional[float],
    *,
    caller: Optional[CallerContext] = None,
    request_kind: str = "native",
) -> InferenceRequest:
    metadata = dict(payload.metadata or {})
    if payload.scope:
        metadata["scope"] = payload.scope
    if caller is not None:
        metadata["tenant_id"] = caller.tenant_id
        metadata["principal_id"] = caller.principal_id
        metadata["auth_mode"] = caller.auth_mode
    metadata["request_kind"] = request_kind
    sampling: Dict[str, Any] = {}
    if payload.temperature is not None:
        sampling["temperature"] = payload.temperature
    if payload.top_p is not None:
        sampling["top_p"] = payload.top_p
    if payload.max_tokens is not None:
        sampling["max_tokens"] = payload.max_tokens
    if sampling:
        metadata["sampling"] = sampling
    output_len = int(payload.max_tokens if payload.max_tokens is not None else payload.output_len)
    timeout_s = payload.timeout_s if payload.timeout_s is not None else default_request_timeout_s
    return InferenceRequest(
        prompt=payload.prompt,
        input_len=payload.input_len or max(1, len(payload.prompt.split())),
        output_len=max(1, output_len),
        metadata=metadata,
        request_id=payload.request_id,
        priority=payload.priority,
        timeout_s=timeout_s,
    )


def _submission_payload(context: ServingRequestContext) -> Dict[str, Any]:
    tenant_id = str((context.request.metadata or {}).get("tenant_id", ""))
    return {
        "request_id": context.request_id,
        "state": context.state.value,
        "finish_reason": context.finish_reason,
        "tenant_id": tenant_id,
        "result_url": f"/v1/requests/{context.request_id}",
        "events_url": f"/v1/requests/{context.request_id}/events",
        "cancel_url": f"/v1/requests/{context.request_id}/cancel",
        "websocket_url": f"/v1/ws/requests/{context.request_id}",
    }


def _request_status_payload(context: ServingRequestContext) -> Dict[str, Any]:
    return {
        "request_id": context.request_id,
        "state": context.state.value,
        "finish_reason": context.finish_reason,
        "output_text": context.output_text,
        "error": context.error,
        "metadata": dict(context.result_metadata),
        "request_metadata": dict(context.request.metadata or {}),
        "metrics": context.to_request_metrics().to_dict(),
    }


def _event_envelope(event: AsyncRequestEvent) -> Dict[str, Any]:
    return {
        "event_type": event.event_type,
        "payload": _event_payload(event),
    }


def _event_payload(event: AsyncRequestEvent) -> Dict[str, Any]:
    payload = {
        "request_id": event.request_id,
        "state": event.state,
        "output_text": event.output_text,
        "delta_text": event.delta_text,
        "token_id": event.token_id,
        "token_index": event.token_index,
        "finish_reason": event.finish_reason,
        "error": event.error,
        "metadata": dict(event.metadata),
    }
    if event.metrics is not None:
        payload["metrics"] = event.metrics.to_dict()
    return payload


def _encode_sse(event_name: str, payload: Dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _encode_openai_sse(payload: Dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _encode_openai_done() -> str:
    return "data: [DONE]\n\n"


def _sse_headers() -> Dict[str, str]:
    return {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }


def _validate_payload(payload: Dict[str, Any]) -> ServeRequestPayload:
    validator = getattr(ServeRequestPayload, "model_validate", None)
    if callable(validator):
        return validator(payload)
    return ServeRequestPayload.parse_obj(payload)


def _build_security_state(config: ServeGovernanceConfig) -> ServeSecurityState:
    principals: Dict[str, PrincipalRecord] = {}
    for raw_token in config.api_keys:
        token = str(raw_token).strip()
        if not token:
            continue
        principal_id = f"api_key:{token[-6:]}" if len(token) >= 6 else f"api_key:{token}"
        principals[token] = PrincipalRecord(
            token=token,
            principal_id=principal_id,
            tenant_id=None,
        )
    rate_limiter = (
        InMemoryRateLimiter(config.rate_limit_rpm)
        if config.rate_limit_rpm is not None
        else None
    )
    return ServeSecurityState(
        config=config,
        principals=principals,
        rate_limiter=rate_limiter,
    )


def _build_request_logger(config: ServeGovernanceConfig):
    if not config.enable_request_logging:
        return None
    return setup_logger(
        config.service_name,
        use_json=True,
        log_to_file=config.log_to_file,
        log_to_console=config.log_to_console,
    )


def _build_audit_logger(config: ServeGovernanceConfig) -> Optional[TenantAuditLogger]:
    if not config.enable_audit_logging:
        return None
    return TenantAuditLogger(base_dir=Path(config.audit_log_dir))


def _authorize_http_request(
    request: Request,
    security_state: ServeSecurityState,
    *,
    rate_limited: bool,
) -> CallerContext:
    token = _extract_api_key(getattr(request, "headers", None))
    principal = _resolve_principal(token, security_state)
    caller = CallerContext(
        principal_id=principal.principal_id,
        tenant_id=_resolve_tenant_id(
            headers=getattr(request, "headers", None),
            default_tenant=security_state.config.default_tenant,
            tenant_header=security_state.config.tenant_header,
            bound_tenant=principal.tenant_id,
        ),
        auth_mode="api_key" if security_state.auth_enabled else "none",
        client_host=_client_host(getattr(request, "client", None)),
        user_agent=_header_get(getattr(request, "headers", None), "user-agent") or "",
    )
    if rate_limited:
        _enforce_rate_limit(caller, security_state)
    return caller


async def _authorize_websocket(
    websocket: WebSocket,
    security_state: ServeSecurityState,
    *,
    rate_limited: bool,
) -> Optional[CallerContext]:
    try:
        token = _extract_api_key(
            getattr(websocket, "headers", None),
            query_params=getattr(websocket, "query_params", None),
        )
        principal = _resolve_principal(token, security_state)
        caller = CallerContext(
            principal_id=principal.principal_id,
            tenant_id=_resolve_tenant_id(
                headers=getattr(websocket, "headers", None),
                default_tenant=security_state.config.default_tenant,
                tenant_header=security_state.config.tenant_header,
                bound_tenant=principal.tenant_id,
            ),
            auth_mode="api_key" if security_state.auth_enabled else "none",
            client_host=_client_host(getattr(websocket, "client", None)),
            user_agent=_header_get(getattr(websocket, "headers", None), "user-agent") or "",
        )
        if rate_limited:
            _enforce_rate_limit(caller, security_state)
        return caller
    except HTTPException as exc:
        await websocket.send_json({
            "event_type": "error",
            "detail": exc.detail,
            "status_code": exc.status_code,
        })
        await websocket.close(code=4401 if exc.status_code == 401 else 4429)
        return None


def _extract_api_key(
    headers: Any,
    *,
    query_params: Any = None,
) -> Optional[str]:
    authorization = _header_get(headers, "authorization")
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip()
        if token:
            return token
    header_token = _header_get(headers, "x-api-key")
    if header_token:
        return header_token
    if query_params is not None:
        getter = getattr(query_params, "get", None)
        if callable(getter):
            token = getter("api_key")
            if token:
                return str(token)
    return None


def _resolve_principal(
    token: Optional[str],
    security_state: ServeSecurityState,
) -> PrincipalRecord:
    if not security_state.auth_enabled:
        return PrincipalRecord(token="", principal_id="anonymous", tenant_id=None)
    if not token:
        raise HTTPException(status_code=401, detail="缺少 API key")
    principal = security_state.principals.get(token)
    if principal is None:
        raise HTTPException(status_code=401, detail="API key 无效")
    return principal


def _resolve_tenant_id(
    *,
    headers: Any,
    default_tenant: str,
    tenant_header: str,
    bound_tenant: Optional[str],
) -> str:
    if bound_tenant:
        return bound_tenant
    tenant = _header_get(headers, tenant_header)
    return tenant or default_tenant


def _enforce_rate_limit(
    caller: CallerContext,
    security_state: ServeSecurityState,
) -> None:
    if security_state.rate_limiter is None:
        return
    allowed, retry_after_s = security_state.rate_limiter.check(caller.rate_limit_key)
    if allowed:
        return
    raise HTTPException(
        status_code=429,
        detail=f"请求过于频繁，请 {retry_after_s}s 后重试",
    )


def _context_visible_to_caller(
    context: ServingRequestContext,
    caller: CallerContext,
) -> bool:
    metadata = context.request.metadata or {}
    tenant_id = str(metadata.get("tenant_id", caller.tenant_id))
    return tenant_id == caller.tenant_id


def _header_get(headers: Any, name: str) -> Optional[str]:
    if headers is None:
        return None
    getter = getattr(headers, "get", None)
    if callable(getter):
        value = getter(name)
        if value is None:
            value = getter(name.lower())
        if value is None:
            value = getter(name.title())
        if value is not None:
            return str(value)
    if isinstance(headers, Mapping):
        target = name.lower()
        for key, value in headers.items():
            if str(key).lower() == target:
                return str(value)
    return None


def _client_host(client: Any) -> str:
    return str(getattr(client, "host", "") or "")


def _log_submission(
    logger: Any,
    *,
    audit_logger: Optional[TenantAuditLogger],
    endpoint: str,
    context: ServingRequestContext,
    caller: Optional[CallerContext],
    request_kind: str,
) -> None:
    fields = {
        "event": "request.accepted",
        "endpoint": endpoint,
        "request_id": context.request_id,
        "tenant_id": caller.tenant_id if caller is not None else "",
        "principal_id": caller.principal_id if caller is not None else "",
        "auth_mode": caller.auth_mode if caller is not None else "none",
        "request_kind": request_kind,
        "state": context.state.value,
    }
    _write_audit_event(audit_logger, fields)
    if logger is None:
        return
    logger.info(
        "request.accepted",
        extra={
            "extra_fields": fields,
        },
    )


async def _log_completion(
    logger: Any,
    handle: AsyncRequestHandle,
    context: ServingRequestContext,
    *,
    audit_logger: Optional[TenantAuditLogger],
    endpoint: str,
    caller: Optional[CallerContext],
    request_kind: str,
) -> None:
    try:
        result = await handle.aresult(timeout=None)
        metrics = result.metrics.to_dict() if result.metrics is not None else {}
        fields = {
            "event": "request.completed",
            "endpoint": endpoint,
            "request_id": context.request_id,
            "tenant_id": caller.tenant_id if caller is not None else "",
            "principal_id": caller.principal_id if caller is not None else "",
            "auth_mode": caller.auth_mode if caller is not None else "none",
            "request_kind": request_kind,
            "state": result.state,
            "finish_reason": result.finish_reason,
            "error": result.error,
            "metrics": metrics,
        }
        _write_audit_event(audit_logger, fields)
        if logger is None:
            return
        logger.info(
            "request.completed",
            extra={
                "extra_fields": fields,
            },
        )
    except Exception as exc:
        fields = {
            "event": "request.logging_failed",
            "endpoint": endpoint,
            "request_id": context.request_id,
            "tenant_id": caller.tenant_id if caller is not None else "",
            "principal_id": caller.principal_id if caller is not None else "",
            "auth_mode": caller.auth_mode if caller is not None else "none",
            "request_kind": request_kind,
            "error": str(exc),
        }
        _write_audit_event(audit_logger, fields)
        if logger is None:
            return
        logger.warning(
            "request.logging_failed",
            extra={
                "extra_fields": fields,
            },
        )


def _write_audit_event(
    audit_logger: Optional[TenantAuditLogger],
    fields: Dict[str, Any],
) -> None:
    if audit_logger is None:
        return
    audit_logger.write_event(dict(fields))


def _public_model_name(engine: Any) -> str:
    model_path = str(getattr(engine.config, "model_path", "") or "")
    return Path(model_path).name or "fusion_infer"


def _status_code_for_context(context: ServingRequestContext) -> int:
    if context.state == ServingRequestState.REJECTED:
        return 429
    if context.state == ServingRequestState.TIMED_OUT:
        return 408
    if context.state == ServingRequestState.CANCELLED:
        return 409
    if context.state == ServingRequestState.FAILED:
        return 500
    return 202 if context.state != ServingRequestState.FINISHED else 200


def _result_wait_timeout(default_request_timeout_s: Optional[float]) -> float:
    if default_request_timeout_s is None:
        return 120.0
    return max(5.0, float(default_request_timeout_s) + 5.0)


def _normalize_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                item_type = str(item.get("type", ""))
                if item_type in {"text", "input_text", "output_text"}:
                    parts.append(str(item.get("text", "")))
                else:
                    parts.append(str(item.get("content", item.get("text", ""))))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part)
    if isinstance(content, dict):
        if "text" in content:
            return str(content["text"])
        if "content" in content:
            return _normalize_message_text(content["content"])
    return str(content)


def _chat_payload_to_serve_payload(payload: OpenAIChatCompletionsPayload) -> ServeRequestPayload:
    lines = []
    for message in payload.messages:
        lines.append(f"{message.role}: {_normalize_message_text(message.content)}")
    lines.append("assistant:")
    prompt = "\n".join(lines)
    metadata = dict(payload.metadata or {})
    if payload.user:
        metadata["openai_user"] = payload.user
    return ServeRequestPayload(
        prompt=prompt,
        input_len=max(1, len(prompt.split())),
        output_len=max(1, int(payload.max_tokens or 128)),
        metadata=metadata,
        temperature=payload.temperature,
        top_p=payload.top_p,
        max_tokens=payload.max_tokens,
    )


def _responses_payload_to_serve_payload(payload: OpenAIResponsesPayload) -> ServeRequestPayload:
    prompt = _render_responses_prompt(payload)
    metadata = dict(payload.metadata or {})
    if payload.user:
        metadata["openai_user"] = payload.user
    return ServeRequestPayload(
        prompt=prompt,
        input_len=max(1, len(prompt.split())),
        output_len=max(1, int(payload.max_output_tokens or 128)),
        metadata=metadata,
        temperature=payload.temperature,
        top_p=payload.top_p,
        max_tokens=payload.max_output_tokens,
    )


def _render_responses_prompt(payload: OpenAIResponsesPayload) -> str:
    parts = []
    if payload.instructions:
        parts.append(f"system: {payload.instructions}")
    content = payload.input
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict):
                role = str(item.get("role", "user"))
                parts.append(f"{role}: {_normalize_message_text(item.get('content', item))}")
            else:
                parts.append(f"user: {_normalize_message_text(item)}")
    elif isinstance(content, dict):
        role = str(content.get("role", "user"))
        parts.append(f"{role}: {_normalize_message_text(content.get('content', content))}")
    else:
        parts.append(f"user: {_normalize_message_text(content)}")
    parts.append("assistant:")
    return "\n".join(parts)


def _usage_from_context(context: ServingRequestContext) -> Dict[str, int]:
    metrics = context.to_request_metrics()
    prompt_tokens = int(metrics.prompt_tokens or 0)
    completion_tokens = int(metrics.completion_tokens or 0)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def _normalize_finish_reason(finish_reason: str) -> str:
    if finish_reason in {"stop", "length"}:
        return finish_reason
    if "length" in finish_reason or "timeout" in finish_reason:
        return "length"
    return "stop"


def _openai_chat_completion_response(
    *,
    completion_id: str,
    created: int,
    model_name: str,
    result: AsyncRequestResult,
    context: ServingRequestContext,
) -> Dict[str, Any]:
    usage = _usage_from_context(context)
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": result.output_text,
                },
                "finish_reason": _normalize_finish_reason(result.finish_reason),
            }
        ],
        "usage": usage,
    }


async def _openai_chat_stream(
    handle: AsyncRequestHandle,
    completion_id: str,
    created: int,
    model_name: str,
) -> Iterable[str]:
    yield _encode_openai_sse(
        {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant"},
                    "finish_reason": None,
                }
            ],
        }
    )
    async for event in handle.aevents():
        if event.event_type == "token":
            yield _encode_openai_sse(
                {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": event.delta_text},
                            "finish_reason": None,
                        }
                    ],
                }
            )
            continue
        if event.is_terminal:
            yield _encode_openai_sse(
                {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": _normalize_finish_reason(event.finish_reason),
                        }
                    ],
                }
            )
            break
    yield _encode_openai_done()


def _openai_responses_response(
    *,
    response_id: str,
    created: int,
    model_name: str,
    result: AsyncRequestResult,
    context: ServingRequestContext,
) -> Dict[str, Any]:
    usage = _usage_from_context(context)
    return {
        "id": response_id,
        "object": "response",
        "created_at": created,
        "status": "completed",
        "model": model_name,
        "output": [
            {
                "id": f"msg_{context.request_id}",
                "type": "message",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": result.output_text,
                        "annotations": [],
                    }
                ],
            }
        ],
        "usage": {
            "input_tokens": usage["prompt_tokens"],
            "output_tokens": usage["completion_tokens"],
            "total_tokens": usage["total_tokens"],
        },
    }


async def _openai_responses_stream(
    handle: AsyncRequestHandle,
    response_id: str,
    created: int,
    model_name: str,
) -> Iterable[str]:
    yield _encode_sse(
        "response.created",
        {
            "type": "response.created",
            "response": {
                "id": response_id,
                "object": "response",
                "created_at": created,
                "status": "in_progress",
                "model": model_name,
            },
        },
    )
    final_output_text = ""
    async for event in handle.aevents():
        if event.event_type == "token":
            final_output_text = event.output_text
            yield _encode_sse(
                "response.output_text.delta",
                {
                    "type": "response.output_text.delta",
                    "response_id": response_id,
                    "delta": event.delta_text,
                    "output_index": 0,
                    "content_index": 0,
                },
            )
            continue
        if event.is_terminal:
            final_output_text = event.output_text
            yield _encode_sse(
                "response.output_text.done",
                {
                    "type": "response.output_text.done",
                    "response_id": response_id,
                    "text": final_output_text,
                    "output_index": 0,
                    "content_index": 0,
                },
            )
            yield _encode_sse(
                "response.completed",
                {
                    "type": "response.completed",
                    "response": {
                        "id": response_id,
                        "object": "response",
                        "created_at": created,
                        "status": "completed",
                        "model": model_name,
                    },
                },
            )
            break


def _openai_error_response_for_result(
    result: AsyncRequestResult,
    context: ServingRequestContext,
) -> JSONResponse:
    if result.state == "rejected" or context.state == ServingRequestState.REJECTED:
        return _openai_error_response(
            message="请求队列已满",
            status_code=429,
            error_type="rate_limit_error",
            code="queue_rejected",
        )
    if result.state == "timed_out":
        return _openai_error_response(
            message="请求执行超时",
            status_code=408,
            error_type="server_error",
            code="timed_out",
        )
    if result.state == "cancelled":
        return _openai_error_response(
            message="请求已取消",
            status_code=409,
            error_type="invalid_request_error",
            code="cancelled",
        )
    return _openai_error_response(
        message=result.error or "服务内部错误",
        status_code=500,
        error_type="server_error",
        code="internal_error",
    )


def _openai_error_response_from_http_exception(exc: HTTPException) -> JSONResponse:
    error_type = "invalid_request_error"
    code = None
    if exc.status_code == 401:
        error_type = "authentication_error"
        code = "invalid_api_key"
    elif exc.status_code == 429:
        error_type = "rate_limit_error"
        code = "rate_limit_exceeded"
    return _openai_error_response(
        message=str(exc.detail),
        status_code=exc.status_code,
        error_type=error_type,
        code=code,
    )


def _openai_error_response(
    *,
    message: str,
    status_code: int,
    error_type: str,
    code: Optional[str],
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": error_type,
                "param": None,
                "code": code,
            }
        },
    )
