# SPDX-License-Identifier: Apache-2.0
"""Start a standalone RouteInfra Controller."""

from __future__ import annotations

import argparse
import os

import uvicorn

from routeinfra.api import create_controller_app
from routeinfra.control import ControllerService, PlanSigner
from routeinfra.store import open_state_store


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the RouteInfra Controller")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--database",
        default=os.environ.get("ROUTEINFRA_DATABASE_URL", "./routeinfra-controller.db"),
    )
    args = parser.parse_args()
    secret = os.environ.get("ROUTEINFRA_PLAN_SECRET", "").encode("utf-8")
    if len(secret) < 32:
        raise SystemExit("ROUTEINFRA_PLAN_SECRET must contain at least 32 bytes")
    service = ControllerService(
        store=open_state_store(args.database),
        signer=PlanSigner(secret),
    )
    uvicorn.run(create_controller_app(service), host=args.host, port=args.port)
