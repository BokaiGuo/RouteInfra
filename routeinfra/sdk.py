# SPDX-License-Identifier: Apache-2.0
"""Client SDK implementing Controller plan lookup followed by direct Agent execution."""

from __future__ import annotations

import json
from typing import Any, Mapping, Optional
from urllib.request import ProxyHandler, Request, build_opener

from routeinfra.contracts import RouteRequest, execution_plan_from_dict


class HTTPTransport:
    def __init__(self, timeout_s: float = 300.0) -> None:
        self.timeout_s = timeout_s

    def post_json(
        self,
        url: str,
        payload: Mapping[str, Any],
        headers: Optional[Mapping[str, str]] = None,
    ) -> dict[str, Any]:
        request = Request(
            url,
            data=json.dumps(dict(payload)).encode("utf-8"),
            headers={"Content-Type": "application/json", **dict(headers or {})},
            method="POST",
        )
        with build_opener(ProxyHandler({})).open(request, timeout=self.timeout_s) as response:
            result = json.loads(response.read().decode("utf-8"))
        if not isinstance(result, dict):
            raise RuntimeError("RouteInfra endpoint returned a non-object response")
        return result


class RouteInfraClient:
    def __init__(
        self,
        controller_endpoint: str,
        *,
        transport: Optional[Any] = None,
        api_key: Optional[str] = None,
    ) -> None:
        self.controller_endpoint = controller_endpoint.rstrip("/")
        self.transport = transport or HTTPTransport()
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def route(self, request: RouteRequest) -> tuple[Any, dict[str, Any]]:
        receipt = self.transport.post_json(
            f"{self.controller_endpoint}/v1/route", request.to_dict(), headers=self.headers
        )
        selected = receipt.get("selected_plan")
        if not isinstance(selected, dict):
            raise RuntimeError("controller returned no feasible execution plan")
        return execution_plan_from_dict(selected), receipt

    def chat(self, request: RouteRequest) -> dict[str, Any]:
        plan, _ = self.route(request)
        payload = {
            "model": plan.model.variant_id,
            "messages": [{"role": "user", "content": request.prompt}],
            "max_tokens": request.output_tokens,
            "stream": False,
            "route_plan": plan.to_dict(),
        }
        return self.transport.post_json(
            f"{plan.agent_endpoint.rstrip('/')}/v1/chat/completions",
            payload,
            headers=self.headers,
        )
