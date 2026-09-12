# SPDX-License-Identifier: Apache-2.0
"""Emit executable runtime and model artifact diagnostics as JSON."""

from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

from routeinfra.adapters import builtin_runtime_adapters
from routeinfra.evidence import inspect_model_artifact
from routeinfra.plugins import builtin_plugin_registry, discover_device_capability, discover_device_snapshot
from routeinfra.core.logging import setup_logger, parse_log_level

# Version info
__version__ = "0.1.0"


def collect_diagnostics(
    model_ref: Optional[str] = None,
    *,
    discover_entry_points: bool = True,
) -> dict[str, Any]:
    """Collect local facts without loading models or mutating the host.

    The result deliberately keeps package discovery separate from execution
    evidence. This makes the command useful on CPU-only machines and prevents
    an importable third-party package from being reported as production-ready.
    """
    adapters = builtin_runtime_adapters()
    with ThreadPoolExecutor(max_workers=len(adapters)) as pool:
        probes = dict(zip(adapters, pool.map(lambda item: item.probe(), adapters.values())))
    device = discover_device_snapshot()
    device_receipt = discover_device_capability(device)
    registry = builtin_plugin_registry()
    discovery_error = None
    if discover_entry_points:
        try:
            registry.discover()
        except Exception as exc:  # defensive guard for unusual metadata implementations
            discovery_error = f"{type(exc).__name__}: {exc}"
    plugin_results = {}
    for plugin in registry.values():
        try:
            probe = plugin.health_check(device)
        except Exception as exc:
            plugin_results[plugin.manifest.plugin_id] = {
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
            continue
        plugin_results[plugin.manifest.plugin_id] = {
            "manifest": plugin.manifest.to_dict(),
            "probe": probe.to_dict(),
        }

    payload: dict[str, Any] = {
        "schema_version": "routeinfra.doctor.v2",
        "device": {
            "snapshot": device.to_dict(),
            "capability_receipt": device_receipt.to_dict(),
        },
        "plugins": plugin_results,
        "plugin_discovery_error": discovery_error,
        "plugin_discovery_errors": registry.discovery_errors,
        "runtimes": {
            name: {
                **asdict(probe),
                "state": probe.state.value,
                "failure_code": probe.failure_code.value if probe.failure_code else None,
            }
            for name, probe in probes.items()
        },
        "model": asdict(inspect_model_artifact(model_ref)) if model_ref else None,
    }
    if payload["model"] and payload["model"]["failure_code"] is not None:
        payload["model"]["failure_code"] = payload["model"]["failure_code"].value
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect RouteInfra runtime, device, and plugin capabilities")
    parser.add_argument("--model", help="Model reference to inspect")
    parser.add_argument("--output", type=Path, help="Output file path (default: stdout)")
    parser.add_argument(
        "--log-level",
        default="warning",
        choices=["debug", "info", "warning", "error", "critical"],
        help="Logging level (default: warning)",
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
        "routeinfra.doctor",
        level=log_level,
        log_to_file=False,
        log_to_console=True,
    )

    logger.info("Starting RouteInfra diagnostics")
    if args.model:
        logger.info(f"Inspecting model: {args.model}")

    payload = collect_diagnostics(args.model)
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
        logger.info(f"Diagnostics written to {args.output}")
    else:
        print(rendered)
