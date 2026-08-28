# SPDX-License-Identifier: Apache-2.0
"""CLI for generating report artifacts from observability JSONL exports."""

from __future__ import annotations

import argparse
from pathlib import Path

from routeinfra.observability import write_observability_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate report/plot artifacts from observability JSONL")
    parser.add_argument("input_path", type=str, help="Path to observability JSONL file")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for generated report artifacts (defaults to <input>.report/)",
    )
    parser.add_argument(
        "--report-name",
        type=str,
        default="observability_report",
        help="Base filename for generated outputs",
    )
    args = parser.parse_args()

    input_path = Path(args.input_path)
    output_dir = Path(args.output_dir) if args.output_dir else input_path.with_suffix(".report")
    outputs = write_observability_report(
        input_path,
        output_dir=output_dir,
        report_name=args.report_name,
    )
    print(f"Summary JSON: {outputs['summary_json']}")
    print(f"Markdown report: {outputs['markdown']}")
    print(f"SVG plot: {outputs['svg_plot']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
