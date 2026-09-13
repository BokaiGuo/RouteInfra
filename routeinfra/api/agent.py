# SPDX-License-Identifier: Apache-2.0
"""Agent OpenAI-compatible execution endpoint guarded by signed plans."""

from __future__ import annotations

import json
import time
from collections.abc import Iterable
from typing import Any, Callable, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse, PlainTextResponse

from routeinfra.agent import AgentService
from routeinfra.agent.lifecycle import Loader, Unloader
from routeinfra.contracts import execution_plan_from_dict
from routeinfra.control import PlanVerificationError
from routeinfra.metrics import MetricsCollector


def create_agent_app(
    service: AgentService,
    *,
    load: Loader,
    invoke: Callable[[Any, dict[str, Any]], Any],
    unload: Optional[Unloader] = None,
    metrics: Optional[MetricsCollector] = None,
) -> FastAPI:
    app = FastAPI(title="RouteInfra Agent", version="0.1.0")
    app.state.agent = service
    app.state.metrics = metrics or MetricsCollector()

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "component": "routeinfra-agent", "node_id": service.node_id}

    @app.get("/health/live")
    def liveness() -> dict:
        """Kubernetes liveness probe - checks if service is running."""
        return {"status": "alive", "component": "routeinfra-agent", "node_id": service.node_id}

    @app.get("/health/ready")
    def readiness() -> dict:
        """Kubernetes readiness probe - checks if service can handle execution."""
        return {
            "status": "ready",
            "component": "routeinfra-agent",
            "node_id": service.node_id,
        }

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        payload = await request.json()
        plan_payload = payload.get("route_plan")
        if not isinstance(plan_payload, dict):
            return JSONResponse(status_code=401, content={"error": "signed route_plan is required"})

        start_time = time.time()
        try:
            plan = execution_plan_from_dict(plan_payload)
            result = service.execute(
                plan,
                payload,
                load=load,
                invoke=invoke,
                unload=unload,
            )
            latency = time.time() - start_time

            # Extract token count if available in result
            tokens = 0
            if isinstance(result, dict):
                usage = result.get("usage", {})
                tokens = usage.get("completion_tokens", 0)

            app.state.metrics.record_execution(success=True, latency_seconds=latency, tokens=tokens)

        except PlanVerificationError as exc:
            latency = time.time() - start_time
            app.state.metrics.record_execution(success=False, latency_seconds=latency)
            return JSONResponse(status_code=401, content={"error": str(exc)})
        except (MemoryError, TimeoutError) as exc:
            latency = time.time() - start_time
            app.state.metrics.record_execution(success=False, latency_seconds=latency)
            return JSONResponse(status_code=503, content={"error": str(exc)})

        if payload.get("stream") and isinstance(result, Iterable) and not isinstance(result, (dict, str, bytes)):
            def events():
                for item in result:
                    data = item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
                    yield f"data: {data}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(events(), media_type="text/event-stream")
        return result

    @app.get("/metrics")
    def metrics() -> PlainTextResponse:
        """Prometheus metrics endpoint."""
        return PlainTextResponse(app.state.metrics.export_prometheus())

    return app
