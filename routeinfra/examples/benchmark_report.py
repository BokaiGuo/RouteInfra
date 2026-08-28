# SPDX-License-Identifier: Apache-2.0
"""CLI for generating markdown/json reports from benchmark smoke outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

from routeinfra.benchmark import write_benchmark_smoke_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate report artifacts from benchmark smoke outputs")
    parser.add_argument("root_dir", type=str, help="Benchmark smoke root directory")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for generated report artifacts (defaults to <root>/report/)",
    )
    parser.add_argument(
        "--report-name",
        type=str,
        default="benchmark_smoke_report",
        help="Base filename for generated outputs",
    )
    args = parser.parse_args()

    root_dir = Path(args.root_dir)
    output_dir = Path(args.output_dir) if args.output_dir else root_dir / "report"
    outputs = write_benchmark_smoke_report(
        root_dir,
        output_dir=output_dir,
        report_name=args.report_name,
    )
    print(f"Summary JSON: {outputs['summary_json']}")
    print(f"Markdown report: {outputs['markdown']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
