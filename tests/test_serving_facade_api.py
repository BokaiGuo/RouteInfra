# SPDX-License-Identifier: Apache-2.0
"""Tests for the FastAPI streaming serving facade."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.routing import APIRoute
from starlette.routing import WebSocketRoute

from routeinfra.serve import (
    OpenAIChatCompletionsPayload,
    OpenAIResponsesPayload,
    ServeGovernanceConfig,
    ServeRequestPayload,
    create_serving_app,
)
from tests.test_async_serving_api import _build_engine


class _StaticRequest:
    def __init__(self, headers: dict[str, str] | None = None, client_host: str = "127.0.0.1"):
        self.headers = headers or {}
        self.client = SimpleNamespace(host=client_host)

    async def is_disconnected(self) -> bool:
        return False


class _MemoryWebSocket:
    def __init__(
        self,
        incoming_messages: list[dict[str, Any]],
        *,
        headers: dict[str, str] | None = None,
        query_params: dict[str, str] | None = None,
        client_host: str = "127.0.0.1",
    ):
        self._incoming = asyncio.Queue()
        for item in incoming_messages:
            self._incoming.put_nowait(item)
        self.sent: list[dict[str, Any]] = []
        self.accepted = False
        self.closed = False
        self.close_code: int | None = None
        self.headers = headers or {}
        self.query_params = query_params or {}
        self.client = SimpleNamespace(host=client_host)

    async def accept(self) -> None:
        self.accepted = True

    async def receive_json(self) -> dict[str, Any]:
        return await self._incoming.get()

    async def send_json(self, payload: dict[str, Any]) -> None:
        self.sent.append(payload)

    async def close(self, code: int = 1000) -> None:
        self.closed = True
        self.close_code = code


class _ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def test_serving_facade_submit_and_poll_result():
    async def _run() -> None:
        app = _build_app()
        app.state.start_runtime()
        try:
            submit = _get_http_endpoint(app, "/v1/requests", "POST")
            get_request = _get_http_endpoint(app, "/v1/requests/{request_id}", "GET")

            response = await submit(
                ServeRequestPayload(
                    prompt="alpha beta gamma",
                    output_len=4,
                    request_id="req-http-0",
                ),
                _StaticRequest(),
            )
            assert isinstance(response, JSONResponse)
            assert response.status_code == 202
            payload = json.loads(response.body.decode("utf-8"))
            assert payload["request_id"] == "req-http-0"

            deadline = time.time() + 5.0
            state_payload = {}
            while time.time() < deadline:
                state_payload = await get_request("req-http-0", _StaticRequest())
                if state_payload["state"] in {"finished", "cancelled", "timed_out", "failed"}:
                    break
                await asyncio.sleep(0.02)

            assert state_payload["state"] == "finished"
            assert state_payload["output_text"]
            assert state_payload["metrics"]["completion_tokens"] >= 1
        finally:
            app.state.stop_runtime()

    asyncio.run(_run())


def test_serving_facade_sse_stream_endpoint():
    async def _run() -> None:
        app = _build_app()
        app.state.start_runtime()
        try:
            stream_endpoint = _get_http_endpoint(app, "/v1/requests/stream", "POST")
            response = await stream_endpoint(
                ServeRequestPayload(
                    prompt="alpha beta gamma",
                    output_len=4,
                    request_id="req-sse-0",
                ),
                _StaticRequest(),
            )
            assert isinstance(response, StreamingResponse)
            chunks = []
            async for chunk in response.body_iterator:
                text = chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk
                chunks.append(text)
            events = _parse_named_sse_chunks(chunks)
            event_names = [name for name, _ in events]
            assert "accepted" in event_names
            assert "token" in event_names
            assert events[-1][0] == "finished"
            assert events[-1][1]["output_text"]
        finally:
            app.state.stop_runtime()

    asyncio.run(_run())


def test_serving_facade_websocket_stream_endpoint():
    async def _run() -> None:
        app = _build_app()
        app.state.start_runtime()
        try:
            websocket_endpoint = _get_websocket_endpoint(app, "/v1/ws/requests")
            websocket = _MemoryWebSocket(
                incoming_messages=[
                    {
                        "prompt": "alpha beta gamma delta",
                        "output_len": 4,
                        "request_id": "req-ws-0",
                    }
                ]
            )
            await websocket_endpoint(websocket)
            event_types = [item["event_type"] for item in websocket.sent]
            assert websocket.accepted
            assert "accepted" in event_types
            assert "token" in event_types
            assert event_types[-1] == "finished"
            assert websocket.sent[-1]["payload"]["output_text"]
        finally:
            app.state.stop_runtime()

    asyncio.run(_run())


def test_openai_chat_completions_nonstream_response():
    async def _run() -> None:
        app = _build_app()
        app.state.start_runtime()
        try:
            endpoint = _get_http_endpoint(app, "/v1/chat/completions", "POST")
            response = await endpoint(
                OpenAIChatCompletionsPayload(
                    model="dummy",
                    messages=[
                        {"role": "system", "content": "be concise"},
                        {"role": "user", "content": "say hello"},
                    ],
                    max_tokens=4,
                ),
                _StaticRequest(),
            )
            assert isinstance(response, dict)
            assert response["object"] == "chat.completion"
            assert response["choices"][0]["message"]["role"] == "assistant"
            assert response["usage"]["completion_tokens"] >= 1
        finally:
            app.state.stop_runtime()

    asyncio.run(_run())


def test_openai_chat_completions_stream_response():
    async def _run() -> None:
        app = _build_app()
        app.state.start_runtime()
        try:
            endpoint = _get_http_endpoint(app, "/v1/chat/completions", "POST")
            response = await endpoint(
                OpenAIChatCompletionsPayload(
                    model="dummy",
                    messages=[{"role": "user", "content": "stream me"}],
                    max_tokens=4,
                    stream=True,
                ),
                _StaticRequest(),
            )
            assert isinstance(response, StreamingResponse)
            chunks = []
            async for chunk in response.body_iterator:
                text = chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk
                chunks.append(text)
            payloads, done_seen = _parse_openai_data_sse(chunks)
            assert done_seen
            assert payloads[0]["object"] == "chat.completion.chunk"
            assert any(item["choices"][0]["delta"].get("content") for item in payloads[1:-1])
        finally:
            app.state.stop_runtime()

    asyncio.run(_run())


def test_openai_responses_nonstream_response():
    async def _run() -> None:
        app = _build_app()
        app.state.start_runtime()
        try:
            endpoint = _get_http_endpoint(app, "/v1/responses", "POST")
            response = await endpoint(
                OpenAIResponsesPayload(
                    model="dummy",
                    input="hello responses api",
                    max_output_tokens=4,
                ),
                _StaticRequest(),
            )
            assert isinstance(response, dict)
            assert response["object"] == "response"
            assert response["status"] == "completed"
            assert response["output"][0]["content"][0]["type"] == "output_text"
        finally:
            app.state.stop_runtime()

    asyncio.run(_run())


def test_serving_facade_requires_api_key_when_configured():
    async def _run() -> None:
        app = _build_app(
            governance=ServeGovernanceConfig(
                api_keys=["secret-1"],
                enable_request_logging=False,
            )
        )
        app.state.start_runtime()
        try:
            endpoint = _get_http_endpoint(app, "/v1/requests", "POST")
            with pytest.raises(HTTPException) as exc:
                await endpoint(
                    ServeRequestPayload(prompt="hello", output_len=2, request_id="req-auth-0"),
                    _StaticRequest(),
                )
            assert exc.value.status_code == 401

            response = await endpoint(
                ServeRequestPayload(prompt="hello", output_len=2, request_id="req-auth-1"),
                _StaticRequest(headers={"authorization": "Bearer secret-1"}),
            )
            assert isinstance(response, JSONResponse)
            assert response.status_code == 202
        finally:
            app.state.stop_runtime()

    asyncio.run(_run())


def test_serving_facade_rate_limit_and_tenant_tag():
    async def _run() -> None:
        app = _build_app(
            governance=ServeGovernanceConfig(
                api_keys=["secret-1"],
                default_tenant="shared",
                rate_limit_rpm=1,
                enable_request_logging=False,
            )
        )
        app.state.start_runtime()
        try:
            endpoint = _get_http_endpoint(app, "/v1/requests", "POST")
            request = _StaticRequest(
                headers={
                    "authorization": "Bearer secret-1",
                    "x-tenant-id": "team-a",
                }
            )
            response = await endpoint(
                ServeRequestPayload(prompt="hello", output_len=2, request_id="req-tenant-0"),
                request,
            )
            assert isinstance(response, JSONResponse)
            context = app.state.async_server.get_context("req-tenant-0")
            assert context is not None
            assert context.request.metadata["tenant_id"] == "team-a"
            assert context.request.metadata["principal_id"].startswith("api_key:")

            with pytest.raises(HTTPException) as exc:
                await endpoint(
                    ServeRequestPayload(prompt="again", output_len=2, request_id="req-tenant-1"),
                    request,
                )
            assert exc.value.status_code == 429
        finally:
            app.state.stop_runtime()

    asyncio.run(_run())


def test_serving_facade_request_logging(monkeypatch):
    async def _run() -> None:
        handler = _ListHandler()
        logger = logging.getLogger("test.serve.logger")
        logger.handlers = []
        logger.setLevel(logging.INFO)
        logger.propagate = False
        logger.addHandler(handler)
        monkeypatch.setattr("routeinfra.serve.app.setup_logger", lambda *args, **kwargs: logger)

        app = _build_app(
            governance=ServeGovernanceConfig(
                enable_request_logging=True,
                log_to_console=False,
                log_to_file=False,
                service_name="test.serve.logger",
            )
        )
        app.state.start_runtime()
        try:
            submit = _get_http_endpoint(app, "/v1/requests", "POST")
            get_request = _get_http_endpoint(app, "/v1/requests/{request_id}", "GET")
            await submit(
                ServeRequestPayload(prompt="hello", output_len=3, request_id="req-log-0"),
                _StaticRequest(headers={"x-tenant-id": "team-log"}),
            )

            deadline = time.time() + 5.0
            while time.time() < deadline:
                state_payload = await get_request("req-log-0", _StaticRequest(headers={"x-tenant-id": "team-log"}))
                if state_payload["state"] == "finished":
                    break
                await asyncio.sleep(0.02)

            await asyncio.sleep(0.05)
            events = [getattr(record, "extra_fields", {}).get("event") for record in handler.records]
            assert "request.accepted" in events
            assert "request.completed" in events
            completed = next(record for record in handler.records if getattr(record, "extra_fields", {}).get("event") == "request.completed")
            assert completed.extra_fields["request_id"] == "req-log-0"
            assert completed.extra_fields["tenant_id"] == "team-log"
        finally:
            app.state.stop_runtime()

    asyncio.run(_run())


def _build_app(governance: ServeGovernanceConfig | None = None):
    if governance is None:
        governance = ServeGovernanceConfig(enable_request_logging=False, log_to_console=False, log_to_file=False)
    return create_serving_app(
        _build_engine(),
        default_request_timeout_s=5.0,
        manage_engine_lifecycle=False,
        governance=governance,
    )


def _get_http_endpoint(app, path: str, method: str):
    for route in app.routes:
        if isinstance(route, APIRoute) and route.path == path and method in route.methods:
            return route.endpoint
    raise AssertionError(f"未找到 HTTP 路由: {method} {path}")


def _get_websocket_endpoint(app, path: str):
    for route in app.routes:
        if isinstance(route, WebSocketRoute) and route.path == path:
            return route.endpoint
    raise AssertionError(f"未找到 WebSocket 路由: {path}")


def _parse_named_sse_chunks(chunks: list[str]) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    current_event = ""
    current_data = ""
    for chunk in chunks:
        for line in chunk.splitlines():
            if line.startswith("event: "):
                current_event = line.split(": ", 1)[1]
            elif line.startswith("data: "):
                current_data = line.split(": ", 1)[1]
        if current_event and current_data:
            events.append((current_event, json.loads(current_data)))
            current_event = ""
            current_data = ""
    return events


def _parse_openai_data_sse(chunks: list[str]) -> tuple[list[dict[str, Any]], bool]:
    payloads: list[dict[str, Any]] = []
    done_seen = False
    for chunk in chunks:
        for line in chunk.splitlines():
            if not line.startswith("data: "):
                continue
            body = line.split(": ", 1)[1]
            if body == "[DONE]":
                done_seen = True
                continue
            payloads.append(json.loads(body))
    return payloads, done_seen
