# SPDX-License-Identifier: Apache-2.0
"""Agent OpenAI-compatible execution endpoint guarded by signed plans."""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any, Callable, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from routeinfra.agent import AgentService
from routeinfra.agent.lifecycle import Loader, Unloader
from routeinfra.contracts import execution_plan_from_dict
from routeinfra.control import PlanVerificationError


def create_agent_app(
    service: AgentService,
    *,
    load: Loader,
    invoke: Callable[[Any, dict[str, Any]], Any],
    unload: Optional[Unloader] = None,
) -> FastAPI:
    app = FastAPI(title="RouteInfra Agent", version="0.1.0")
    app.state.agent = service

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "component": "routeinfra-agent", "node_id": service.node_id}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        payload = await request.json()
        plan_payload = payload.get("route_plan")
        if not isinstance(plan_payload, dict):
            return JSONResponse(status_code=401, content={"error": "signed route_plan is required"})
        try:
            plan = execution_plan_from_dict(plan_payload)
            result = service.execute(
                plan,
                payload,
                load=load,
                invoke=invoke,
                unload=unload,
            )
        except PlanVerificationError as exc:
            return JSONResponse(status_code=401, content={"error": str(exc)})
        except (MemoryError, TimeoutError) as exc:
            return JSONResponse(status_code=503, content={"error": str(exc)})

        if payload.get("stream") and isinstance(result, Iterable) and not isinstance(result, (dict, str, bytes)):
            def events():
                for item in result:
                    data = item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
                    yield f"data: {data}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(events(), media_type="text/event-stream")
        return result

    return app
