# SPDX-License-Identifier: Apache-2.0
"""CLI for generating release-facing baseline benchmark report scaffolds."""

from __future__ import annotations

import argparse
from pathlib import Path

from routeinfra.benchmark import write_release_baseline_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a release-facing baseline benchmark report scaffold")
    parser.add_argument("smoke_root_dir", type=str, help="Benchmark smoke root directory")
    parser.add_argument("--baseline-summary", type=str, default=None)
    parser.add_argument("--candidate-summary", type=str, default=None)
    parser.add_argument("--hybrid-summary", type=str, default=None)
    parser.add_argument("--release-tag", type=str, default="")
    parser.add_argument("--owner", type=str, default="")
    parser.add_argument("--compared-against", type=str, default="")
    parser.add_argument("--hardware", type=str, default="")
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--config-path", type=str, default="")
    parser.add_argument("--config-profile", type=str, default="")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for generated report artifacts (defaults to <smoke_root>/release_report/)",
    )
    parser.add_argument(
        "--report-name",
        type=str,
        default="release_baseline_report",
        help="Base filename for generated outputs",
    )
    args = parser.parse_args()

    smoke_root_dir = Path(args.smoke_root_dir)
    output_dir = Path(args.output_dir) if args.output_dir else smoke_root_dir / "release_report"
    outputs = write_release_baseline_report(
        smoke_root_dir=smoke_root_dir,
        output_dir=output_dir,
        report_name=args.report_name,
        baseline_summary=args.baseline_summary,
        candidate_summary=args.candidate_summary,
        hybrid_summary=args.hybrid_summary,
        release_tag=args.release_tag,
        owner=args.owner,
        compared_against=args.compared_against,
        hardware=args.hardware,
        model=args.model,
        config_path=args.config_path,
        config_profile=args.config_profile,
    )
    print(f"Summary JSON: {outputs['summary_json']}")
    print(f"Markdown report: {outputs['markdown']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
