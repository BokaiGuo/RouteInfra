# SPDX-License-Identifier: Apache-2.0
"""CLI for comparing benchmark summary outputs."""

from __future__ import annotations

import sys

from routeinfra.benchmark.compare import (
    BenchmarkComparisonConfig,
    compare_summary_files,
    save_comparison_report,
)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Compare benchmark summary outputs")
    parser.add_argument("--candidate-summary", required=True)
    parser.add_argument("--reference-summary", required=True)
    parser.add_argument("--candidate-case", default=None)
    parser.add_argument("--reference-case", default=None)
    parser.add_argument("--min-tokens-per-second-ratio", type=float, default=0.50)
    parser.add_argument("--min-throughput-ratio", type=float, default=0.50)
    parser.add_argument("--no-require-matching-prompt-tokens", action="store_true")
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    report = compare_summary_files(
        candidate_summary=args.candidate_summary,
        reference_summary=args.reference_summary,
        candidate_case=args.candidate_case,
        reference_case=args.reference_case,
        config=BenchmarkComparisonConfig(
            min_tokens_per_second_ratio=args.min_tokens_per_second_ratio,
            min_throughput_ratio=args.min_throughput_ratio,
            require_matching_prompt_tokens=not args.no_require_matching_prompt_tokens,
        ),
    )

    print(f"Candidate: {report['candidate']['name']} ({report['candidate']['framework']})")
    print(f"Reference: {report['reference']['name']} ({report['reference']['framework']})")
    for key, value in sorted(report["comparisons"].items()):
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")
    if args.output_json:
        save_comparison_report(report, args.output_json)
        print(f"Comparison report: {args.output_json}")
    if not report["passed"]:
        for item in report["failures"]:
            print(f"FAIL: {item}")
        return 1
    print("Comparison passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
