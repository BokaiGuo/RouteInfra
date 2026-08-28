# SPDX-License-Identifier: Apache-2.0
"""Report helpers for benchmark smoke / regression outputs."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from routeinfra.benchmark.compare import load_summary_rows


def _safe_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _format_number(value: float | int | None, *, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def _load_first_summary_row(path: str | Path | None) -> Dict[str, str]:
    if not path:
        return {}
    rows = load_summary_rows(path)
    return dict(rows[0]) if rows else {}


def _first_nonempty(*values: Any) -> str:
    for value in values:
        if value not in (None, ""):
            return str(value)
    return ""


def _delta(candidate: float | None, baseline: float | None) -> float | None:
    if candidate is None or baseline is None:
        return None
    return candidate - baseline


def _load_case_rows(root_dir: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for summary_path in sorted(root_dir.glob("*/summary.csv")):
        data = load_summary_rows(summary_path)
        if not data:
            continue
        row = dict(data[0])
        row["case_dir"] = summary_path.parent.name
        row["summary_path"] = str(summary_path)
        rows.append(row)
    return rows


def _load_comparison_reports(root_dir: Path) -> List[Dict[str, Any]]:
    reports: List[Dict[str, Any]] = []
    for report_path in sorted(root_dir.glob("comparison_*.json")):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["report_path"] = str(report_path)
        reports.append(report)
    return reports


def summarize_benchmark_smoke_outputs(root_dir: str | Path) -> Dict[str, Any]:
    """Summarize a benchmark smoke output directory for report rendering."""
    root = Path(root_dir)
    case_rows = _load_case_rows(root)
    comparison_reports = _load_comparison_reports(root)

    cases: List[Dict[str, Any]] = []
    for row in case_rows:
        cases.append(
            {
                "case_dir": row["case_dir"],
                "name": row.get("name") or "",
                "framework": row.get("framework") or "",
                "preset": row.get("preset") or "",
                "cache_policy": row.get("cache_policy") or "",
                "schedule_policy": row.get("schedule_policy") or "",
                "request_count": _safe_int(row.get("request_count")),
                "throughput_req_per_s": _safe_float(row.get("throughput_req_per_s")),
                "tokens_per_second": _safe_float(row.get("tokens_per_second")),
                "p50_latency_ms": _safe_float(row.get("p50_latency_ms")),
                "avg_matched_tokens": _safe_float(row.get("avg_matched_tokens")),
                "avg_effective_cache_hit_tokens": _safe_float(row.get("avg_effective_cache_hit_tokens")),
                "prefetch_attempt_count": _safe_int(row.get("prefetch_attempt_count")),
                "prefetch_timeout_count": _safe_int(row.get("prefetch_timeout_count")),
                "summary_path": row["summary_path"],
            }
        )

    comparisons: List[Dict[str, Any]] = []
    failed = 0
    for report in comparison_reports:
        passed = bool(report.get("passed"))
        if not passed:
            failed += 1
        comparisons.append(
            {
                "comparison_id": Path(report["report_path"]).stem,
                "candidate": report.get("candidate", {}).get("name") or "",
                "reference": report.get("reference", {}).get("name") or "",
                "passed": passed,
                "tokens_per_second_ratio": _safe_float(report.get("comparisons", {}).get("tokens_per_second_ratio")),
                "throughput_req_per_s_ratio": _safe_float(
                    report.get("comparisons", {}).get("throughput_req_per_s_ratio")
                ),
                "failures": list(report.get("failures") or []),
                "report_path": report["report_path"],
            }
        )

    return {
        "root_dir": str(root),
        "case_count": len(cases),
        "comparison_count": len(comparisons),
        "failed_comparison_count": failed,
        "cases": cases,
        "comparisons": comparisons,
    }


def render_benchmark_smoke_markdown(summary: Dict[str, Any]) -> str:
    """Render a compact markdown report for benchmark smoke outputs."""
    lines = [
        "# Benchmark Smoke Report",
        "",
        "## Overview",
        f"- root_dir: `{summary.get('root_dir') or 'n/a'}`",
        f"- case_count: `{summary.get('case_count', 0)}`",
        f"- comparison_count: `{summary.get('comparison_count', 0)}`",
        f"- failed_comparison_count: `{summary.get('failed_comparison_count', 0)}`",
        "",
        "## Case Summary",
        "| Case | Framework | Preset | Cache | Req | tok/s | throughput | avg matched | avg effective hit | prefetch attempts | prefetch timeouts |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for case in summary.get("cases") or []:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(case.get("case_dir") or ""),
                    str(case.get("framework") or ""),
                    str(case.get("preset") or ""),
                    str(case.get("cache_policy") or ""),
                    _format_number(case.get("request_count"), digits=0),
                    _format_number(case.get("tokens_per_second")),
                    _format_number(case.get("throughput_req_per_s")),
                    _format_number(case.get("avg_matched_tokens")),
                    _format_number(case.get("avg_effective_cache_hit_tokens")),
                    _format_number(case.get("prefetch_attempt_count"), digits=0),
                    _format_number(case.get("prefetch_timeout_count"), digits=0),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Compare Gates",
            "| Gate | Candidate | Reference | Passed | tok/s ratio | throughput ratio |",
            "|---|---|---|---|---:|---:|",
        ]
    )
    for item in summary.get("comparisons") or []:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(item.get("comparison_id") or ""),
                    str(item.get("candidate") or ""),
                    str(item.get("reference") or ""),
                    "yes" if item.get("passed") else "no",
                    _format_number(item.get("tokens_per_second_ratio")),
                    _format_number(item.get("throughput_req_per_s_ratio")),
                ]
            )
            + " |"
        )

    failing = [item for item in (summary.get("comparisons") or []) if not item.get("passed")]
    lines.extend(["", "## Failing Gates"])
    if not failing:
        lines.append("- none")
    else:
        for item in failing:
            lines.append(
                f"- `{item.get('candidate')}` vs `{item.get('reference')}`: "
                + "; ".join(item.get("failures") or ["unknown failure"])
            )

    lines.extend(
        [
            "",
            "## Artifact Paths",
        ]
    )
    for case in summary.get("cases") or []:
        lines.append(f"- `{case.get('case_dir')}` summary: `{case.get('summary_path')}`")
    for item in summary.get("comparisons") or []:
        lines.append(
            f"- compare `{item.get('candidate')}` vs `{item.get('reference')}`: `{item.get('report_path')}`"
        )
    lines.append("")
    return "\n".join(lines)


def write_benchmark_smoke_report(
    root_dir: str | Path,
    *,
    output_dir: str | Path,
    report_name: str = "benchmark_smoke_report",
) -> Dict[str, Path]:
    """Write JSON + markdown report artifacts for benchmark smoke outputs."""
    summary = summarize_benchmark_smoke_outputs(root_dir)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    summary_path = destination / f"{report_name}.summary.json"
    markdown_path = destination / f"{report_name}.md"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(render_benchmark_smoke_markdown(summary), encoding="utf-8")
    return {
        "summary_json": summary_path,
        "markdown": markdown_path,
    }


def summarize_release_baseline_report_inputs(
    *,
    smoke_root_dir: str | Path,
    baseline_summary: str | Path | None = None,
    candidate_summary: str | Path | None = None,
    hybrid_summary: str | Path | None = None,
    release_tag: str = "",
    owner: str = "",
    compared_against: str = "",
    hardware: str = "",
    model: str = "",
    config_path: str = "",
    config_profile: str = "",
) -> Dict[str, Any]:
    """Build a release-facing report context from smoke outputs plus selected summaries."""
    smoke_summary = summarize_benchmark_smoke_outputs(smoke_root_dir)
    baseline_row = _load_first_summary_row(baseline_summary)
    candidate_row = _load_first_summary_row(candidate_summary)
    hybrid_row = _load_first_summary_row(hybrid_summary)

    report_date = datetime.now(timezone.utc).date().isoformat()
    git_commit = _first_nonempty(
        candidate_row.get("git_commit"),
        baseline_row.get("git_commit"),
        hybrid_row.get("git_commit"),
    )
    run_ids = [
        value
        for value in [
            candidate_row.get("run_id"),
            baseline_row.get("run_id"),
            hybrid_row.get("run_id"),
        ]
        if value
    ]
    compared_configs = []
    for label, row in [
        ("baseline", baseline_row),
        ("candidate", candidate_row),
        ("hybrid reference", hybrid_row),
    ]:
        compared_configs.append(
            {
                "label": label,
                "name": row.get("name") or label,
                "framework": row.get("framework") or "",
                "preset": row.get("preset") or "",
                "cache_policy": row.get("cache_policy") or "",
                "schedule_policy": row.get("schedule_policy") or "",
                "notes": "",
            }
        )

    workload_matrix = []
    for label, row in [
        ("baseline", baseline_row),
        ("candidate", candidate_row),
        ("hybrid reference", hybrid_row),
    ]:
        if not row:
            continue
        workload_matrix.append(
            {
                "case": row.get("name") or label,
                "input_len": _safe_int(row.get("input_len")),
                "output_len": _safe_int(row.get("output_len")),
                "request_count": _safe_int(row.get("request_count")),
                "concurrency": _safe_int(row.get("batch_size")),
                "why": f"{label} release comparison case",
            }
        )

    metric_rows = []
    for label, key in [
        ("throughput_req_per_s", "throughput_req_per_s"),
        ("tokens_per_second", "tokens_per_second"),
        ("p50_latency_ms", "p50_latency_ms"),
        ("p95_latency_ms", "p95_latency_ms"),
        ("p50_ttft_ms", "p50_ttft_ms"),
        ("p50_tpot_ms", "p50_tpot_ms"),
        ("peak_memory_gb", "peak_memory_gb"),
        ("avg_matched_tokens", "avg_matched_tokens"),
        ("avg_effective_cache_hit_tokens", "avg_effective_cache_hit_tokens"),
        ("prefetch_timeout_ratio", "prefetch_timeout_ratio"),
    ]:
        baseline_value = _safe_float(baseline_row.get(key))
        candidate_value = _safe_float(candidate_row.get(key))
        metric_rows.append(
            {
                "metric": label,
                "baseline": baseline_value,
                "candidate": candidate_value,
                "delta": _delta(candidate_value, baseline_value),
                "interpretation": "",
            }
        )

    smoke_failed = [item for item in smoke_summary.get("comparisons") or [] if not item.get("passed")]
    smoke_report_path = Path(smoke_root_dir) / "report" / "benchmark_smoke_report.md"

    return {
        "metadata": {
            "release_tag": release_tag or "<fill-release-tag>",
            "report_date": report_date,
            "owner": owner or "<fill-owner>",
            "git_commit": git_commit or "<fill-git-commit>",
            "compared_against": compared_against or "<fill-compared-against>",
            "hardware": hardware or "<fill-hardware>",
            "model": model or _first_nonempty(candidate_row.get("model_path"), baseline_row.get("model_path")) or "<fill-model>",
            "config_path": config_path or _first_nonempty(candidate_row.get("config_path"), baseline_row.get("config_path")) or "<fill-config-path>",
            "config_profile": config_profile
            or _first_nonempty(candidate_row.get("config_profile"), baseline_row.get("config_profile"))
            or "<fill-config-profile>",
        },
        "smoke_gate": {
            "root_dir": str(smoke_root_dir),
            "status": "pass" if not smoke_failed else "fail",
            "comparison_count": smoke_summary.get("comparison_count", 0),
            "failed_comparison_count": smoke_summary.get("failed_comparison_count", 0),
            "failed_comparisons": smoke_failed,
            "notes": "",
        },
        "release_scope": {
            "benchmark_matrix_id": "release-baseline-report",
            "run_ids": run_ids,
            "baseline_summary": str(baseline_summary) if baseline_summary else "",
            "candidate_summary": str(candidate_summary) if candidate_summary else "",
            "hybrid_summary": str(hybrid_summary) if hybrid_summary else "",
            "reproducible": "unknown",
        },
        "questions": [
            "`fusion_infer` 主线是否相对 baseline 保持正收益？",
            "request latency / TTFT / TPOT 的变化方向是什么？",
            "hybrid KV 的收益是否仍然成立？",
            "fault-injection 场景下是否出现不可接受退化？",
        ],
        "compared_configurations": compared_configs,
        "workload_matrix": workload_matrix,
        "key_metrics": metric_rows,
        "artifacts": {
            "benchmark_output_root": str(smoke_root_dir),
            "baseline_summary": str(baseline_summary) if baseline_summary else "",
            "candidate_summary": str(candidate_summary) if candidate_summary else "",
            "hybrid_summary": str(hybrid_summary) if hybrid_summary else "",
            "comparison_reports": [item.get("report_path") for item in smoke_summary.get("comparisons") or []],
            "smoke_report_markdown": str(smoke_report_path) if smoke_report_path.exists() else "",
        },
    }


def render_release_baseline_report_markdown(summary: Dict[str, Any]) -> str:
    """Render a release-facing baseline benchmark report scaffold."""
    metadata = summary.get("metadata") or {}
    smoke_gate = summary.get("smoke_gate") or {}
    release_scope = summary.get("release_scope") or {}
    lines = [
        "# Release-Facing Baseline Benchmark Report",
        "",
        "## Report Metadata",
        f"- release tag: `{metadata.get('release_tag') or 'n/a'}`",
        f"- report date: `{metadata.get('report_date') or 'n/a'}`",
        f"- owner: `{metadata.get('owner') or 'n/a'}`",
        f"- git commit: `{metadata.get('git_commit') or 'n/a'}`",
        f"- compared against: `{metadata.get('compared_against') or 'n/a'}`",
        f"- hardware: `{metadata.get('hardware') or 'n/a'}`",
        f"- model: `{metadata.get('model') or 'n/a'}`",
        f"- config path / profile: `{metadata.get('config_path') or 'n/a'}` / `{metadata.get('config_profile') or 'n/a'}`",
        "",
        "## Executive Summary",
        "- TODO: summarize the release goal and the overall baseline vs candidate outcome.",
        "- TODO: call out the biggest win, the biggest regression risk, and the release recommendation.",
        "",
        "## Gate Status",
        "",
        "### Smoke Gate",
        f"- status: `{smoke_gate.get('status') or 'n/a'}`",
        f"- comparison_count: `{smoke_gate.get('comparison_count', 0)}`",
        f"- failed_comparison_count: `{smoke_gate.get('failed_comparison_count', 0)}`",
    ]
    failing = smoke_gate.get("failed_comparisons") or []
    if not failing:
        lines.append("- failed smoke comparisons: `none`")
    else:
        for item in failing:
            lines.append(
                f"- failed smoke comparison: `{item.get('comparison_id')}` "
                f"({item.get('candidate')} vs {item.get('reference')})"
            )
    lines.extend(
        [
            "- notes: TODO",
            "",
            "### Release Benchmark Scope",
            f"- benchmark matrix id: `{release_scope.get('benchmark_matrix_id') or 'n/a'}`",
            f"- run_ids: `{', '.join(release_scope.get('run_ids') or []) or 'n/a'}`",
            f"- baseline summary: `{release_scope.get('baseline_summary') or 'n/a'}`",
            f"- candidate summary: `{release_scope.get('candidate_summary') or 'n/a'}`",
            f"- hybrid summary: `{release_scope.get('hybrid_summary') or 'n/a'}`",
            f"- reproducible: `{release_scope.get('reproducible') or 'n/a'}`",
            "",
            "## Questions This Report Answers",
        ]
    )
    for question in summary.get("questions") or []:
        lines.append(f"- {question}")

    lines.extend(
        [
            "",
            "## Compared Configurations",
            "| Label | Name | Framework / Preset | Cache Policy | Schedule Policy | Notes |",
            "|---|---|---|---|---|---|",
        ]
    )
    for item in summary.get("compared_configurations") or []:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(item.get("label") or ""),
                    str(item.get("name") or ""),
                    f"{item.get('framework') or ''} / {item.get('preset') or ''}",
                    str(item.get("cache_policy") or ""),
                    str(item.get("schedule_policy") or ""),
                    str(item.get("notes") or "TODO"),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Workload Matrix",
            "| Case | Input Len | Output Len | Request Count | Concurrency | Why It Exists |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for item in summary.get("workload_matrix") or []:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(item.get("case") or ""),
                    _format_number(item.get("input_len"), digits=0),
                    _format_number(item.get("output_len"), digits=0),
                    _format_number(item.get("request_count"), digits=0),
                    _format_number(item.get("concurrency"), digits=0),
                    str(item.get("why") or ""),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Key Metrics Table",
            "| Metric | Baseline | Candidate | Delta | Interpretation |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for item in summary.get("key_metrics") or []:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(item.get("metric") or ""),
                    _format_number(item.get("baseline")),
                    _format_number(item.get("candidate")),
                    _format_number(item.get("delta")),
                    str(item.get("interpretation") or "TODO"),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Main Findings",
            "",
            "### 1. Mainline Serving",
            "- TODO: what improved",
            "- TODO: what regressed",
            "- TODO: what stayed flat",
            "",
            "### 2. Hybrid KV Path",
            "- TODO: remote hit result",
            "- TODO: local fallback result",
            "- TODO: put-back / second-hit result",
            "- TODO: fault-injection result",
            "",
            "### 3. Telemetry / Observability Confidence",
            "- TODO: request metrics completeness",
            "- TODO: observability export completeness",
            "- TODO: anomalies observed",
            "",
            "## Regressions And Risks",
            "| Risk | Severity | Evidence | Mitigation / Follow-up |",
            "|---|---|---|---|",
            "| TODO | TODO | TODO | TODO |",
            "",
            "## Methodology Notes",
            "- warmup strategy: TODO",
            "- random seed: TODO",
            "- dataset source: TODO",
            "- device / dtype: TODO",
            "- offline / online dependencies: TODO",
            "- whether mock remote KV was used: TODO",
            "",
            "## Artifacts",
        ]
    )
    artifacts = summary.get("artifacts") or {}
    lines.extend(
        [
            f"- benchmark output root: `{artifacts.get('benchmark_output_root') or 'n/a'}`",
            f"- baseline summary: `{artifacts.get('baseline_summary') or 'n/a'}`",
            f"- candidate summary: `{artifacts.get('candidate_summary') or 'n/a'}`",
            f"- hybrid summary: `{artifacts.get('hybrid_summary') or 'n/a'}`",
            f"- smoke report markdown: `{artifacts.get('smoke_report_markdown') or 'n/a'}`",
        ]
    )
    for path in artifacts.get("comparison_reports") or []:
        lines.append(f"- comparison json: `{path}`")

    lines.extend(
        [
            "",
            "## Release Decision",
            "- recommendation: `TODO`",
            "- rationale: TODO",
            "",
            "## Follow-up Checklist",
            "- [ ] smoke gate artifacts attached",
            "- [ ] release benchmark artifacts attached",
            "- [ ] baseline comparison reviewed",
            "- [ ] regressions triaged",
            "- [ ] roadmap / changelog updated if needed",
            "",
        ]
    )
    return "\n".join(lines)


def write_release_baseline_report(
    *,
    smoke_root_dir: str | Path,
    output_dir: str | Path,
    report_name: str = "release_baseline_report",
    baseline_summary: str | Path | None = None,
    candidate_summary: str | Path | None = None,
    hybrid_summary: str | Path | None = None,
    release_tag: str = "",
    owner: str = "",
    compared_against: str = "",
    hardware: str = "",
    model: str = "",
    config_path: str = "",
    config_profile: str = "",
) -> Dict[str, Path]:
    """Write a release-facing baseline benchmark report scaffold."""
    summary = summarize_release_baseline_report_inputs(
        smoke_root_dir=smoke_root_dir,
        baseline_summary=baseline_summary,
        candidate_summary=candidate_summary,
        hybrid_summary=hybrid_summary,
        release_tag=release_tag,
        owner=owner,
        compared_against=compared_against,
        hardware=hardware,
        model=model,
        config_path=config_path,
        config_profile=config_profile,
    )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    summary_path = destination / f"{report_name}.summary.json"
    markdown_path = destination / f"{report_name}.md"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(render_release_baseline_report_markdown(summary), encoding="utf-8")
    return {
        "summary_json": summary_path,
        "markdown": markdown_path,
    }
