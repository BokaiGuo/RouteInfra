# SPDX-License-Identifier: Apache-2.0
"""Start a standalone RouteInfra Controller."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys

import uvicorn

from routeinfra.api import create_controller_app
from routeinfra.control import ControllerService, PlanSigner
from routeinfra.store import open_state_store
from routeinfra.core.logging import setup_logger, parse_log_level

# Version info
__version__ = "0.1.0"

# Global reference for graceful shutdown
_controller_service: ControllerService | None = None


def signal_handler(signum: int, frame) -> None:
    """Handle shutdown signals gracefully."""
    logger = logging.getLogger("routeinfra.controller")
    signal_name = signal.Signals(signum).name
    logger.info(f"Received {signal_name}, shutting down gracefully...")

    if _controller_service:
        try:
            logger.info("Closing controller service...")
            # Cleanup logic if needed (e.g., close database connections)
            logger.info("Controller service closed successfully")
        except Exception as e:
            logger.error(f"Error during shutdown: {e}", exc_info=True)

    sys.exit(0)


def main() -> None:
    global _controller_service

    parser = argparse.ArgumentParser(description="Start the RouteInfra Controller")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8080, help="Port to bind (default: 8080)")
    parser.add_argument(
        "--database",
        default=os.environ.get("ROUTEINFRA_DATABASE_URL", "./routeinfra-controller.db"),
        help="Database URL (default: ./routeinfra-controller.db)",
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
        "routeinfra.controller",
        level=log_level,
        log_to_file=True,
        log_to_console=True,
    )

    # Register signal handlers
    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)

    logger.info(f"Starting RouteInfra Controller v{__version__}")
    logger.info(f"Listening on {args.host}:{args.port}")
    logger.info(f"Database: {args.database}")

    secret = os.environ.get("ROUTEINFRA_PLAN_SECRET", "").encode("utf-8")
    if len(secret) < 32:
        logger.error("ROUTEINFRA_PLAN_SECRET must contain at least 32 bytes")
        raise SystemExit("ROUTEINFRA_PLAN_SECRET must contain at least 32 bytes")

    try:
        _controller_service = ControllerService(
            store=open_state_store(args.database),
            signer=PlanSigner(secret),
        )
        logger.info("Controller service initialized successfully")

        uvicorn.run(
            create_controller_app(_controller_service),
            host=args.host,
            port=args.port,
            log_level=args.log_level.lower(),
        )
    except Exception as e:
        logger.error(f"Failed to start controller: {e}", exc_info=True)
        raise
