#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Audit a low-reuse D case using counterbalanced confirmation and measured cutover."""

import argparse
import json
from pathlib import Path

from routeinfra.research.serving_forks import ActionEvidence
from routeinfra.research.serving_stage2_study import short_window_gate


def audit(confirmation, cutovers, horizon):
    floors = [min(row["direction_savings_ms"]) for row in confirmation["families"]
              if row["parity"] and row["slo"]]
    ceiling = max((max(row["direction_savings_ms"]) for row in confirmation["families"]
                   if row["parity"] and row["slo"]), default=0)
    cost = min(r["cutover"]["total_ms"] for r in cutovers if r["parity"] and r["steady_slo"])
    floor = confirmation["empirical_noise_floor_ms"]
    gross = min(floors, default=0)
    gain = max(0, gross) * horizon
    # The cutover was measured separately and is absent from steady replay;
    # the conservative upper estimate must still not recoup the cutover.
    result = short_window_gate({"kv": ActionEvidence(gain, (cost,), bool(floors))},
                               required_gain=max(1e-9, floor * horizon))
    return result | {"eligible": result["eligible"] and confirmation["confirmed"]
             and gross > floor and ceiling * horizon < cost,
             "horizon_workflows": horizon, "optimistic_gross_ms": ceiling * horizon,
             "minimum_cutover_ms": cost, "noise_floor_ms": floor,
             "scope": "KV action only, not an exhaustive D menu"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmation", type=Path, required=True)
    parser.add_argument("--cutover", type=Path, required=True)
    parser.add_argument("--horizon", type=int, required=True)
    args = parser.parse_args()
    if args.horizon < 1:
        parser.error("horizon must be positive")
    print(json.dumps(audit(json.loads(args.confirmation.read_text()), json.loads(args.cutover.read_text()),
                           args.horizon), indent=2))


if __name__ == "__main__":
    main()
