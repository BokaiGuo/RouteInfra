# SPDX-License-Identifier: Apache-2.0
"""Benchmark harness for the FusionInfer research framework."""

from routeinfra.benchmark.harness import (
    BenchmarkCase,
    run_benchmark_case,
    run_benchmark_suite,
)
from routeinfra.benchmark.compare import (
    BenchmarkComparisonConfig,
    compare_summary_files,
    save_comparison_report,
)
from routeinfra.benchmark.report import (
    render_benchmark_smoke_markdown,
    render_release_baseline_report_markdown,
    summarize_benchmark_smoke_outputs,
    summarize_release_baseline_report_inputs,
    write_benchmark_smoke_report,
    write_release_baseline_report,
)
from routeinfra.benchmark.evidence import (
    classify_benchmark_case_evidence,
    render_evidence_maturity_markdown,
    summarize_evidence_maturity,
    write_evidence_maturity_report,
)
from routeinfra.benchmark.real_evidence import (
    DEFAULT_CONFIG_PATH as REAL_EVIDENCE_CONFIG_PATH,
    RealEvidencePlan,
    build_real_evidence_plan,
    run_real_evidence_plan,
    write_plan_manifest as write_real_evidence_plan_manifest,
)
from routeinfra.benchmark.validator import (
    render_real_evidence_validation_markdown,
    validate_real_evidence_artifact,
    write_real_evidence_validation_report,
)

__all__ = [
    "BenchmarkCase",
    "run_benchmark_case",
    "run_benchmark_suite",
    "BenchmarkComparisonConfig",
    "compare_summary_files",
    "save_comparison_report",
    "summarize_benchmark_smoke_outputs",
    "render_benchmark_smoke_markdown",
    "write_benchmark_smoke_report",
    "summarize_release_baseline_report_inputs",
    "render_release_baseline_report_markdown",
    "write_release_baseline_report",
    "classify_benchmark_case_evidence",
    "summarize_evidence_maturity",
    "render_evidence_maturity_markdown",
    "write_evidence_maturity_report",
    "REAL_EVIDENCE_CONFIG_PATH",
    "RealEvidencePlan",
    "build_real_evidence_plan",
    "run_real_evidence_plan",
    "write_real_evidence_plan_manifest",
    "validate_real_evidence_artifact",
    "render_real_evidence_validation_markdown",
    "write_real_evidence_validation_report",
]
