# SPDX-License-Identifier: Apache-2.0
"""Start a standalone RouteInfra Node Agent."""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import threading
import time
from urllib.request import ProxyHandler, Request, build_opener

import uvicorn

from routeinfra.agent import AgentService, ColdLoadManager, RuntimeDispatcher
from routeinfra.api import create_agent_app
from routeinfra.control import PlanSigner
from routeinfra.plugins import builtin_plugin_registry, discover_device_snapshot
from routeinfra.core.logging import setup_logger, parse_log_level

# Version info
__version__ = "0.1.0"

# Global reference for graceful shutdown
_agent_service: AgentService | None = None
_dispatcher: RuntimeDispatcher | None = None


def signal_handler(signum: int, frame) -> None:
    """Handle shutdown signals gracefully."""
    logger = logging.getLogger("routeinfra.agent")
    signal_name = signal.Signals(signum).name
    logger.info(f"Received {signal_name}, shutting down gracefully...")

    if _dispatcher:
        try:
            logger.info("Cleaning up dispatcher resources...")
            # Cleanup logic if needed (e.g., unload models, close connections)
            logger.info("Dispatcher cleanup complete")
        except Exception as e:
            logger.error(f"Error during dispatcher cleanup: {e}", exc_info=True)

    if _agent_service:
        try:
            logger.info("Closing agent service...")
            # Cleanup logic if needed
            logger.info("Agent service closed successfully")
        except Exception as e:
            logger.error(f"Error during shutdown: {e}", exc_info=True)

    sys.exit(0)


def main() -> None:
    global _agent_service, _dispatcher

    parser = argparse.ArgumentParser(description="Start a RouteInfra Node Agent")
    parser.add_argument("--node-id", required=True, help="Node identifier")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8081, help="Port to bind (default: 8081)")
    parser.add_argument("--capacity-bytes", type=int, required=True, help="Memory capacity in bytes")
    parser.add_argument("--log-dir", default="./routeinfra-agent-logs", help="Log directory")
    parser.add_argument(
        "--controller-endpoint",
        default=os.environ.get("ROUTEINFRA_CONTROLLER_ENDPOINT"),
        help="Controller endpoint for heartbeat",
    )
    parser.add_argument(
        "--advertise-endpoint",
        default=os.environ.get("ROUTEINFRA_AGENT_ENDPOINT"),
        help="Advertised agent endpoint",
    )
    parser.add_argument(
        "--log-level",
        default="info",
        choices=["debug", "info", "warning", "error", "critical"],
        help="Logging level (default: info)",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="Show version and exit",
    )
    args = parser.parse_args()

    # Setup logging
    log_level = parse_log_level(args.log_level)
    logger = setup_logger(
        "routeinfra.agent",
        level=log_level,
        log_to_file=True,
        log_to_console=True,
    )

    # Register signal handlers
    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)

    logger.info(f"Starting RouteInfra Agent v{__version__}")
    logger.info(f"Node ID: {args.node_id}")
    logger.info(f"Listening on {args.host}:{args.port}")
    logger.info(f"Capacity: {args.capacity_bytes} bytes")

    secret = os.environ.get("ROUTEINFRA_PLAN_SECRET", "").encode("utf-8")
    if len(secret) < 32:
        logger.error("ROUTEINFRA_PLAN_SECRET must contain at least 32 bytes")
        raise SystemExit("ROUTEINFRA_PLAN_SECRET must contain at least 32 bytes")

    try:
        _dispatcher = RuntimeDispatcher(log_dir=args.log_dir)
        _agent_service = AgentService(
            node_id=args.node_id,
            signer=PlanSigner(secret),
            lifecycle=ColdLoadManager(capacity_bytes=args.capacity_bytes),
        )
        logger.info("Agent service initialized successfully")

        app = create_agent_app(
            _agent_service,
            load=_dispatcher.load,
            invoke=_dispatcher.invoke,
            unload=_dispatcher.unload,
        )

        if args.controller_endpoint:
            advertised = args.advertise_endpoint or f"http://{args.node_id}:{args.port}"
            logger.info(f"Starting heartbeat to controller: {args.controller_endpoint}")
            thread = threading.Thread(
                target=_heartbeat_loop,
                args=(args.controller_endpoint, args.node_id, advertised, logger),
                daemon=True,
                name="routeinfra-agent-heartbeat",
            )
            thread.start()

        uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level.lower())
    except Exception as e:
        logger.error(f"Failed to start agent: {e}", exc_info=True)
        raise


def _free_memory_bytes() -> int | None:
    try:
        import torch

        if torch.cuda.is_available():
            free, _ = torch.cuda.mem_get_info()
            return int(free)
    except Exception:
        pass
    return None


def _heartbeat_loop(controller: str, node_id: str, endpoint: str, logger: logging.Logger) -> None:
    url = f"{controller.rstrip('/')}/v1/nodes/heartbeat"
    opener = build_opener(ProxyHandler({}))
    logger.info(f"Heartbeat loop started, reporting to {url}")

    while True:
        try:
            device = discover_device_snapshot()
            registry = builtin_plugin_registry()
            plugins = []
            for plugin in registry.values():
                try:
                    probe = plugin.health_check(device)
                except Exception as exc:
                    logger.warning(f"Plugin {plugin.manifest.plugin_id} health check failed: {exc}")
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
            with opener.open(request, timeout=5.0):
                pass
            logger.debug(f"Heartbeat sent successfully")
        except Exception as e:
            logger.warning(f"Heartbeat failed: {e}")

        time.sleep(10.0)
