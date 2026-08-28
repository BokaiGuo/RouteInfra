# SPDX-License-Identifier: Apache-2.0
"""Validators for profile-scoped real-evidence benchmark artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from routeinfra.benchmark.evidence import (
    LONG_CONTEXT_PROMPT_TOKEN_THRESHOLD,
    classify_benchmark_case_evidence,
)

REAL_EVIDENCE_PROFILES = {
    "real_remote_hybrid": "Artifact must prove a non-mock remote backend path.",
    "real_multi_gpu": "Artifact must prove a real multi-GPU path with gpu_count >= 2.",
    "real_long_context": (
        "Artifact must prove actual tokenized prompt length reaches the long-context threshold."
    ),
}


def _load_case_records(root_dir: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for json_path in sorted(root_dir.rglob("*.json")):
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            continue
        if "case" not in payload or "hardware" not in payload or "metrics" not in payload:
            continue
        payload["record_path"] = str(json_path)
        records.append(payload)
    return records


def _infer_profile(root_dir: Path, profile: str | None, records: List[Dict[str, Any]]) -> str:
    if profile:
        return profile
    if root_dir.name in REAL_EVIDENCE_PROFILES:
        return root_dir.name
    for record in records:
        case = dict(record.get("case") or {})
        config_profile = str(case.get("config_profile") or "")
        if config_profile in REAL_EVIDENCE_PROFILES:
            return config_profile
    raise ValueError(
        "无法推断 real evidence profile；请显式提供 --profile，"
        f"可用值: {', '.join(sorted(REAL_EVIDENCE_PROFILES))}"
    )


def _validate_record_for_profile(record: Dict[str, Any], profile: str) -> Dict[str, Any]:
    summary = classify_benchmark_case_evidence(record)
    signals = dict(summary.get("signals") or {})
    actual_prompt_token_stats = dict(summary.get("actual_prompt_token_stats") or {})

    failures: List[str] = []
    if signals.get("dummy_result"):
        failures.append("dummy_result=true")
    if signals.get("fixture_model"):
        failures.append("fixture/dummy model path is not allowed for real evidence")
    if profile == "real_remote_hybrid":
        if summary.get("remote_backend_mode") != "real":
            failures.append("remote profile requires a non-mock real endpoint")
    elif profile == "real_multi_gpu":
        gpu_count = int(summary.get("gpu_count") or 0)
        if gpu_count < 2:
            failures.append("multi-GPU profile requires hardware.gpu_count >= 2")
    elif profile == "real_long_context":
        prompt_max = int(actual_prompt_token_stats.get("max") or 0)
        if prompt_max < LONG_CONTEXT_PROMPT_TOKEN_THRESHOLD:
            failures.append(
                "long-context profile requires actual tokenized prompt "
                f">= {LONG_CONTEXT_PROMPT_TOKEN_THRESHOLD}"
            )
    else:
        raise ValueError(f"未知 real evidence profile: {profile}")

    return {
        "case_name": summary.get("case_name") or "",
        "profile": profile,
        "eligible": not failures,
        "failures": failures,
        "classifier_status": summary.get("status") or "",
        "gpu_count": int(summary.get("gpu_count") or 0),
        "remote_backend_mode": summary.get("remote_backend_mode") or "local_only",
        "actual_prompt_token_stats": actual_prompt_token_stats,
        "record_path": summary.get("record_path") or "",
        "reasons": list(summary.get("reasons") or []),
    }


def validate_real_evidence_artifact(
    root_dir: str | Path,
    *,
    profile: str | None = None,
) -> Dict[str, Any]:
    root = Path(root_dir)
    records = _load_case_records(root)
    resolved_profile = _infer_profile(root, profile, records)
    rule = REAL_EVIDENCE_PROFILES[resolved_profile]
    record_results = [_validate_record_for_profile(record, resolved_profile) for record in records]
    eligible_record_count = len([item for item in record_results if item["eligible"]])
    invalid_record_count = len(record_results) - eligible_record_count
    failures: List[str] = []
    if not record_results:
        failures.append("no benchmark case records found")
    if invalid_record_count:
        failures.append(f"{invalid_record_count} record(s) failed real-evidence validation")

    return {
        "root_dir": str(root),
        "profile": resolved_profile,
        "rule": rule,
        "record_count": len(record_results),
        "eligible_record_count": eligible_record_count,
        "invalid_record_count": invalid_record_count,
        "status": "pass" if not failures else "fail",
        "failures": failures,
        "records": record_results,
    }


def render_real_evidence_validation_markdown(summary: Dict[str, Any]) -> str:
    lines = [
        "# Real Evidence Validation Report",
        "",
        "## Overview",
        f"- root_dir: `{summary.get('root_dir') or 'n/a'}`",
        f"- profile: `{summary.get('profile') or 'n/a'}`",
        f"- status: `{summary.get('status') or 'n/a'}`",
        f"- rule: {summary.get('rule') or 'n/a'}",
        f"- record_count: `{summary.get('record_count', 0)}`",
        f"- eligible_record_count: `{summary.get('eligible_record_count', 0)}`",
        f"- invalid_record_count: `{summary.get('invalid_record_count', 0)}`",
        "",
        "## Record Matrix",
        "| Case | Eligible | GPU Count | Prompt Max | Remote Backend | Why |",
        "|---|---|---|---|---|---|",
    ]
    for item in summary.get("records") or []:
        actual_prompt_token_stats = dict(item.get("actual_prompt_token_stats") or {})
        why = "; ".join(item.get("failures") or []) or "; ".join(item.get("reasons") or []) or "n/a"
        lines.append(
            "| "
            + " | ".join(
                [
                    str(item.get("case_name") or ""),
                    "yes" if item.get("eligible") else "no",
                    str(item.get("gpu_count") or 0),
                    str(actual_prompt_token_stats.get("max") or 0),
                    str(item.get("remote_backend_mode") or "local_only"),
                    why,
                ]
            )
            + " |"
        )

    lines.extend(["", "## Verdict"])
    if summary.get("status") == "pass":
        lines.append("- artifact is eligible to be treated as real evidence")
    else:
        for failure in summary.get("failures") or ["artifact failed validation"]:
            lines.append(f"- {failure}")
    lines.append("")
    return "\n".join(lines)


def write_real_evidence_validation_report(
    root_dir: str | Path,
    *,
    output_dir: str | Path,
    profile: str | None = None,
    report_name: str = "real_evidence_validation",
) -> Dict[str, Path]:
    summary = validate_real_evidence_artifact(root_dir, profile=profile)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    summary_path = destination / f"{report_name}.summary.json"
    markdown_path = destination / f"{report_name}.md"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(render_real_evidence_validation_markdown(summary), encoding="utf-8")
    return {
        "summary_json": summary_path,
        "markdown": markdown_path,
    }
