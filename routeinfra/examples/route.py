# SPDX-License-Identifier: Apache-2.0
"""Inspect a RouteInfra decision without loading a model or starting a server."""

from __future__ import annotations

import argparse
import json
import sys

from routeinfra.routing import RouteInfraRouter, RouteSelectionError, WorkloadProfile


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect a RouteInfra local execution plan")
    parser.add_argument("--model", "--model-path", dest="model_path", required=True)
    parser.add_argument("--input-len", type=int, required=True)
    parser.add_argument("--output-len", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--prefix-reuse-ratio", type=float, default=0.0)
    parser.add_argument("--latency-sensitive", action="store_true")
    parser.add_argument("--allow-cold-start", action="store_true")
    parser.add_argument("--preferred-engines", type=str, default="")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    preferred = tuple(
        item.strip() for item in args.preferred_engines.split(",") if item.strip()
    )
    try:
        decision = RouteInfraRouter().route(
            args.model_path,
            WorkloadProfile(
                input_tokens=args.input_len,
                output_tokens=args.output_len,
                batch_size=args.batch_size,
                prefix_reuse_ratio=args.prefix_reuse_ratio,
                latency_sensitive=args.latency_sensitive,
                allow_cold_start=args.allow_cold_start,
                preferred_engines=preferred,
            ),
        )
    except RouteSelectionError as exc:
        payload = dict(exc.receipt)
        payload["error"] = str(exc)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 2

    payload = decision.to_dict()
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        from pathlib import Path

        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
