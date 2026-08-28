# SPDX-License-Identifier: Apache-2.0
"""Emit executable runtime and model artifact diagnostics as JSON."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from routeinfra.adapters import builtin_runtime_adapters
from routeinfra.evidence import inspect_model_artifact


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect RouteInfra runtime capabilities")
    parser.add_argument("--model")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    adapters = builtin_runtime_adapters()
    with ThreadPoolExecutor(max_workers=len(adapters)) as pool:
        probes = dict(zip(adapters, pool.map(lambda item: item.probe(), adapters.values())))
    payload = {
        "schema_version": "routeinfra.doctor.v1",
        "runtimes": {
            name: {
                **asdict(probe),
                "state": probe.state.value,
                "failure_code": probe.failure_code.value if probe.failure_code else None,
            }
            for name, probe in probes.items()
        },
        "model": asdict(inspect_model_artifact(args.model)) if args.model else None,
    }
    if payload["model"] and payload["model"]["failure_code"] is not None:
        payload["model"]["failure_code"] = payload["model"]["failure_code"].value
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
