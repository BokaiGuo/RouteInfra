# SPDX-License-Identifier: Apache-2.0
"""Controller HTTP API. Token streams never pass through this service."""

from __future__ import annotations

import time
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from routeinfra.contracts import route_request_from_dict
from routeinfra.control import ControllerService
from routeinfra.metrics import MetricsCollector
from routeinfra.plugins import DeviceSnapshot
from routeinfra.routing.planner import NoFeasiblePlan, RoutingCandidate


def create_controller_app(
    service: ControllerService,
    metrics: Optional[MetricsCollector] = None,
) -> FastAPI:
    app = FastAPI(title="RouteInfra Controller", version="0.1.0")
    app.state.controller = service
    app.state.metrics = metrics or MetricsCollector()

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "component": "routeinfra-controller"}

    @app.get("/health/live")
    def liveness() -> dict:
        """Kubernetes liveness probe - checks if service is running."""
        return {"status": "alive", "component": "routeinfra-controller"}

    @app.get("/health/ready")
    def readiness() -> dict:
        """Kubernetes readiness probe - checks if service can handle traffic."""
        node_count = len(service.list_active_nodes())
        candidate_count = len(service.list_candidates())
        is_ready = node_count > 0 or candidate_count > 0

        return {
            "status": "ready" if is_ready else "not_ready",
            "component": "routeinfra-controller",
            "active_nodes": node_count,
            "routing_candidates": candidate_count,
        }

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

        # Record heartbeat metric
        app.state.metrics.record_heartbeat()

        # Update node count metrics
        node_count = len(service.list_active_nodes())
        candidate_count = len(service.list_candidates())
        app.state.metrics.update_node_count(node_count, candidate_count)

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
        start_time = time.time()
        try:
            receipt = service.route(route_request)
            latency = time.time() - start_time
            app.state.metrics.record_route_request(success=True, latency_seconds=latency)
        except NoFeasiblePlan as exc:
            latency = time.time() - start_time
            app.state.metrics.record_route_request(success=False, latency_seconds=latency)
            return JSONResponse(status_code=503, content=exc.receipt.to_dict())
        return receipt.to_dict()

    @app.get("/metrics")
    def metrics() -> PlainTextResponse:
        """Prometheus metrics endpoint."""
        return PlainTextResponse(app.state.metrics.export_prometheus())

    return app
