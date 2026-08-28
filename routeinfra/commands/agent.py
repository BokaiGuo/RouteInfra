# SPDX-License-Identifier: Apache-2.0
"""Start a standalone RouteInfra Node Agent."""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from urllib.request import ProxyHandler, Request, build_opener

import uvicorn

from routeinfra.agent import AgentService, ColdLoadManager, RuntimeDispatcher
from routeinfra.api import create_agent_app
from routeinfra.control import PlanSigner
from routeinfra.plugins import builtin_plugin_registry, discover_device_snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description="Start a RouteInfra Node Agent")
    parser.add_argument("--node-id", required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--capacity-bytes", type=int, required=True)
    parser.add_argument("--log-dir", default="./routeinfra-agent-logs")
    parser.add_argument(
        "--controller-endpoint",
        default=os.environ.get("ROUTEINFRA_CONTROLLER_ENDPOINT"),
    )
    parser.add_argument(
        "--advertise-endpoint",
        default=os.environ.get("ROUTEINFRA_AGENT_ENDPOINT"),
    )
    args = parser.parse_args()
    secret = os.environ.get("ROUTEINFRA_PLAN_SECRET", "").encode("utf-8")
    if len(secret) < 32:
        raise SystemExit("ROUTEINFRA_PLAN_SECRET must contain at least 32 bytes")
    dispatcher = RuntimeDispatcher(log_dir=args.log_dir)
    service = AgentService(
        node_id=args.node_id,
        signer=PlanSigner(secret),
        lifecycle=ColdLoadManager(capacity_bytes=args.capacity_bytes),
    )
    app = create_agent_app(
        service,
        load=dispatcher.load,
        invoke=dispatcher.invoke,
        unload=dispatcher.unload,
    )
    if args.controller_endpoint:
        advertised = args.advertise_endpoint or f"http://{args.node_id}:{args.port}"
        thread = threading.Thread(
            target=_heartbeat_loop,
            args=(args.controller_endpoint, args.node_id, advertised),
            daemon=True,
            name="routeinfra-agent-heartbeat",
        )
        thread.start()
    uvicorn.run(app, host=args.host, port=args.port)


def _free_memory_bytes() -> int | None:
    try:
        import torch

        if torch.cuda.is_available():
            free, _ = torch.cuda.mem_get_info()
            return int(free)
    except Exception:
        pass
    return None


def _heartbeat_loop(controller: str, node_id: str, endpoint: str) -> None:
    url = f"{controller.rstrip('/')}/v1/nodes/heartbeat"
    opener = build_opener(ProxyHandler({}))
    while True:
        device = discover_device_snapshot()
        registry = builtin_plugin_registry()
        plugins = []
        for plugin in registry.values():
            try:
                probe = plugin.health_check(device)
            except Exception as exc:
                plugins.append(
                    {
                        "manifest": plugin.manifest.to_dict(),
                        "probe": {
                            "plugin_id": plugin.manifest.plugin_id,
                            "version": plugin.manifest.version,
                            "state": "unavailable",
                            "checks": {},
                            "detail": f"health check failed: {type(exc).__name__}: {exc}",
                            "failure_code": "runtime_unhealthy",
                        },
                    }
                )
            else:
                plugins.append({"manifest": plugin.manifest.to_dict(), "probe": probe.to_dict()})
        payload = {
            "node_id": node_id,
            "endpoint": endpoint,
            "free_memory_bytes": _free_memory_bytes(),
            "device_snapshot": device.to_dict(),
            "plugins": plugins,
        }
        request = Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with opener.open(request, timeout=5.0):
                pass
        except Exception:
            pass
        time.sleep(10.0)
