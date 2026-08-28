# SPDX-License-Identifier: Apache-2.0
"""CLI for validating whether a benchmark artifact qualifies as real evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from routeinfra.benchmark.validator import write_real_evidence_validation_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate profile-scoped real-evidence benchmark artifacts")
    parser.add_argument("root_dir", type=str, help="Profile artifact root directory")
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Explicit real evidence profile name; defaults to inferring from the root directory",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for generated validation artifacts (defaults to <root>/report/)",
    )
    parser.add_argument(
        "--report-name",
        type=str,
        default="real_evidence_validation",
        help="Base filename for generated outputs",
    )
    args = parser.parse_args()

    root_dir = Path(args.root_dir)
    output_dir = Path(args.output_dir) if args.output_dir else root_dir / "report"
    outputs = write_real_evidence_validation_report(
        root_dir,
        output_dir=output_dir,
        profile=args.profile,
        report_name=args.report_name,
    )
    print(f"Summary JSON: {outputs['summary_json']}")
    print(f"Markdown report: {outputs['markdown']}")
    summary_payload = json.loads(outputs["summary_json"].read_text(encoding="utf-8"))
    if summary_payload.get("status") == "fail":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
