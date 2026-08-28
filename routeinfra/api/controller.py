# SPDX-License-Identifier: Apache-2.0
"""Controller HTTP API. Token streams never pass through this service."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from routeinfra.contracts import route_request_from_dict
from routeinfra.control import ControllerService
from routeinfra.plugins import DeviceSnapshot
from routeinfra.routing.planner import NoFeasiblePlan, RoutingCandidate


def create_controller_app(service: ControllerService) -> FastAPI:
    app = FastAPI(title="RouteInfra Controller", version="0.1.0")
    app.state.controller = service

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "component": "routeinfra-controller"}

    @app.post("/v1/nodes/heartbeat")
    async def heartbeat(request: Request) -> dict:
        payload = await request.json()
        record = service.heartbeat(
            str(payload["node_id"]),
            str(payload["endpoint"]),
            free_memory_bytes=payload.get("free_memory_bytes"),
            device_snapshot=(
                DeviceSnapshot.from_dict(payload["device_snapshot"])
                if isinstance(payload.get("device_snapshot"), dict)
                else None
            ),
            plugin_candidates=tuple(payload.get("plugins") or ()),
        )
        return {
            "node_id": record.node_id,
            "endpoint": record.endpoint,
            "last_heartbeat": record.last_heartbeat.isoformat(),
            "device_fingerprint": (
                record.device_snapshot.fingerprint if record.device_snapshot else None
            ),
            "plugin_count": len(record.plugin_candidates),
        }

    @app.post("/v1/candidates")
    async def publish_candidate(request: Request) -> dict:
        candidate = RoutingCandidate.from_dict(await request.json())
        service.publish_candidate(candidate)
        return {"status": "accepted"}

    @app.post("/v1/route")
    async def route(request: Request):
        route_request = route_request_from_dict(await request.json())
        try:
            receipt = service.route(route_request)
        except NoFeasiblePlan as exc:
            return JSONResponse(status_code=503, content=exc.receipt.to_dict())
        return receipt.to_dict()

    return app
