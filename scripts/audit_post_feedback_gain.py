#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Audit paired Anti-Prior / Post-Feedback Gain JSONL experiments."""

from __future__ import annotations

import argparse
import json
import sys

from routeinfra.research.performance_evolution.anti_prior import (
    AuditError,
    audit_records,
    load_jsonl,
    write_report,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="JSONL file with three matched randomized arms per pair")
    parser.add_argument("--output", required=True, help="write machine-readable audit JSON")
    parser.add_argument("--seed", type=int, default=20261203, help="bootstrap/randomization seed")
    args = parser.parse_args()
    try:
        report = audit_records(load_jsonl(args.input), seed=args.seed)
        write_report(report, args.output)
    except (AuditError, OSError) as exc:
        print(f"audit rejected: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "n_randomized_pairs": report["n_randomized_pairs"],
        "output": args.output,
        "strict_gain_rates": {
            arm: value["strict_post_feedback_gain_rate"]
            for arm, value in report["arms"].items()
        },
        "primary_comparison": report["paired_comparisons"][0],
        "verdict": "audited_records; causal claims still require provenance review",
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
