# SPDX-License-Identifier: Apache-2.0
"""Evidence-maturity helpers for benchmark artifact roots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


EVIDENCE_STATUS_ORDER = {
    "closed": 2,
    "looks_closed": 1,
    "mock_self_proven": 0,
}
LONG_CONTEXT_PROMPT_TOKEN_THRESHOLD = 4096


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


def _is_fixture_model_path(model_path: str) -> bool:
    basename = Path(model_path or "").name
    normalized = basename.lower()
    return normalized.startswith(".ci_") or normalized in {
        "dummy",
        "dummy-model",
        "nonexistent-benchmark-model",
    }


def _declares_long_context(case: Dict[str, Any]) -> bool:
    config_profile = str(case.get("config_profile") or "").lower()
    preset = str(case.get("preset") or "").lower()
    input_len = int(case.get("input_len") or 0)
    output_len = int(case.get("output_len") or 0)
    return (
        "long_context" in config_profile
        or "long_context" in preset
        or input_len >= LONG_CONTEXT_PROMPT_TOKEN_THRESHOLD
        or output_len >= 512
    )


def _declares_multi_gpu(case: Dict[str, Any]) -> bool:
    tp_size = int(case.get("tensor_parallel_size") or 1)
    pp_size = int(case.get("pipeline_parallel_size") or 1)
    return tp_size > 1 or pp_size > 1


def _remote_backend_mode(remote_endpoint: str) -> str:
    if remote_endpoint.startswith("mock://"):
        return "mock"
    if remote_endpoint:
        return "real"
    return "local_only"


def _actual_prompt_token_stats(record: Dict[str, Any]) -> Dict[str, Any]:
    metrics = dict(record.get("metrics") or {})
    stored_stats = metrics.get("actual_prompt_token_stats")
    if isinstance(stored_stats, dict) and "count" in stored_stats:
        return {
            "count": int(stored_stats.get("count") or 0),
            "min": int(stored_stats.get("min") or 0),
            "max": int(stored_stats.get("max") or 0),
            "avg": float(stored_stats.get("avg") or 0.0),
            "total": int(stored_stats.get("total") or 0),
        }

    prompt_tokens: List[int] = []
    for item in record.get("request_metrics") or []:
        if not isinstance(item, dict):
            continue
        value = item.get("prompt_tokens")
        if value is None:
            continue
        try:
            prompt_tokens.append(int(value))
        except (TypeError, ValueError):
            continue

    if not prompt_tokens:
        request_count = int(metrics.get("request_count") or 0)
        total_prompt_tokens = metrics.get("prompt_tokens")
        if request_count == 1 and total_prompt_tokens is not None:
            try:
                prompt_tokens.append(int(total_prompt_tokens))
            except (TypeError, ValueError):
                pass

    if not prompt_tokens:
        return {
            "count": 0,
            "min": 0,
            "max": 0,
            "avg": 0.0,
            "total": 0,
        }

    total = sum(prompt_tokens)
    return {
        "count": len(prompt_tokens),
        "min": min(prompt_tokens),
        "max": max(prompt_tokens),
        "avg": round(total / len(prompt_tokens), 3),
        "total": total,
    }


def classify_benchmark_case_evidence(record: Dict[str, Any]) -> Dict[str, Any]:
    case = dict(record.get("case") or {})
    hardware = dict(record.get("hardware") or {})
    result_metadata = dict(record.get("result_metadata") or {})
    model_path = str(case.get("model_path") or "")
    remote_endpoint = str(case.get("remote_kv_endpoint") or "")
    config_profile = str(case.get("config_profile") or "")
    fixture_model = _is_fixture_model_path(model_path)
    remote_backend_mode = _remote_backend_mode(remote_endpoint)
    mock_remote = remote_backend_mode == "mock"
    real_remote = remote_backend_mode == "real"
    dummy_result = bool(result_metadata.get("dummy_result"))
    cuda_available = bool(hardware.get("cuda_available"))
    gpu_count = int(hardware.get("gpu_count") or 0)
    tp_size = int(case.get("tensor_parallel_size") or 1)
    pp_size = int(case.get("pipeline_parallel_size") or 1)
    declared_multi_gpu = _declares_multi_gpu(case)
    actual_multi_gpu = declared_multi_gpu and gpu_count >= 2
    declared_long_context = _declares_long_context(case)
    actual_prompt_token_stats = _actual_prompt_token_stats(record)
    actual_long_context = (
        int(actual_prompt_token_stats.get("max") or 0) >= LONG_CONTEXT_PROMPT_TOKEN_THRESHOLD
    )

    reasons: List[str] = []
    if dummy_result:
        reasons.append("benchmark result itself was marked as dummy")
    if fixture_model:
        reasons.append("model path is a CI fixture or dummy model")
    if mock_remote:
        reasons.append("remote KV endpoint is mock://")

    if reasons:
        status = "mock_self_proven"
    else:
        if real_remote:
            reasons.append("remote KV endpoint is a non-mock real endpoint")
        else:
            reasons.append("uses the local path only")
        if declared_multi_gpu:
            if actual_multi_gpu:
                reasons.append(f"hardware snapshot shows gpu_count={gpu_count} for TP/PP run")
            else:
                reasons.append(f"declared multi-GPU but hardware snapshot shows gpu_count={gpu_count}")
        elif cuda_available:
            reasons.append(f"hardware snapshot shows gpu_count={gpu_count}")
        else:
            reasons.append("no GPU hardware snapshot")
        if declared_long_context:
            if actual_long_context:
                reasons.append(
                    "actual tokenized prompt max="
                    f"{actual_prompt_token_stats['max']} (threshold {LONG_CONTEXT_PROMPT_TOKEN_THRESHOLD})"
                )
            else:
                reasons.append(
                    "declared long-context but actual tokenized prompt max="
                    f"{actual_prompt_token_stats['max']} < {LONG_CONTEXT_PROMPT_TOKEN_THRESHOLD}"
                )
        elif actual_prompt_token_stats["count"] > 0:
            reasons.append(f"actual tokenized prompt max={actual_prompt_token_stats['max']}")

        capability_proven = real_remote or actual_multi_gpu or actual_long_context
        unmet_requirements: List[str] = []
        if bool(remote_endpoint) and not real_remote:
            unmet_requirements.append("remote profile is not backed by a real endpoint")
        if declared_multi_gpu and not actual_multi_gpu:
            unmet_requirements.append("multi-GPU profile lacks gpu_count >= 2 evidence")
        if declared_long_context and not actual_long_context:
            unmet_requirements.append("long-context profile lacks actual tokenized prompt >= 4096")
        if unmet_requirements:
            reasons.extend(unmet_requirements)
        status = "closed" if capability_proven and not unmet_requirements else "looks_closed"

    return {
        "case_name": case.get("name") or "",
        "framework": case.get("framework") or "",
        "config_profile": config_profile,
        "preset": case.get("preset") or "",
        "cache_policy": case.get("cache_policy") or "",
        "status": status,
        "model_path": model_path,
        "remote_kv_endpoint": remote_endpoint,
        "remote_backend_mode": remote_backend_mode,
        "cuda_available": cuda_available,
        "gpu_count": gpu_count,
        "input_len": int(case.get("input_len") or 0),
        "output_len": int(case.get("output_len") or 0),
        "batch_size": int(case.get("batch_size") or 0),
        "long_context": actual_long_context,
        "multi_gpu": actual_multi_gpu,
        "declared_long_context": declared_long_context,
        "declared_multi_gpu": declared_multi_gpu,
        "actual_prompt_token_stats": actual_prompt_token_stats,
        "signals": {
            "fixture_model": fixture_model,
            "mock_remote": mock_remote,
            "real_remote": real_remote,
            "dummy_result": dummy_result,
            "cuda_available": cuda_available,
            "gpu_count": gpu_count,
            "declared_long_context": declared_long_context,
            "actual_long_context": actual_long_context,
            "declared_multi_gpu": declared_multi_gpu,
            "actual_multi_gpu": actual_multi_gpu,
            "actual_prompt_token_stats": actual_prompt_token_stats,
            "tensor_parallel_size": tp_size,
            "pipeline_parallel_size": pp_size,
        },
        "reasons": reasons,
        "record_path": record.get("record_path") or "",
    }


def summarize_evidence_maturity(root_dir: str | Path) -> Dict[str, Any]:
    root = Path(root_dir)
    records = _load_case_records(root)
    case_summaries = [classify_benchmark_case_evidence(record) for record in records]
    counts = {
        "closed": 0,
        "looks_closed": 0,
        "mock_self_proven": 0,
    }
    for item in case_summaries:
        counts[item["status"]] += 1
    weakest = sorted(
        case_summaries,
        key=lambda item: (EVIDENCE_STATUS_ORDER.get(item["status"], -1), item["case_name"]),
    )
    return {
        "root_dir": str(root),
        "case_count": len(case_summaries),
        "status_counts": counts,
        "cases": case_summaries,
        "weakest_cases": weakest,
    }


def render_evidence_maturity_markdown(summary: Dict[str, Any]) -> str:
    lines = [
        "# Evidence Maturity Report",
        "",
        "## Overview",
        f"- root_dir: `{summary.get('root_dir') or 'n/a'}`",
        f"- case_count: `{summary.get('case_count', 0)}`",
        f"- closed: `{summary.get('status_counts', {}).get('closed', 0)}`",
        f"- looks_closed: `{summary.get('status_counts', {}).get('looks_closed', 0)}`",
        f"- mock_self_proven: `{summary.get('status_counts', {}).get('mock_self_proven', 0)}`",
        "",
        "## Case Matrix",
        "| Case | Profile | Status | GPU Count | Prompt Max | Remote KV | Why |",
        "|---|---|---|---|---|---|---|",
    ]
    for item in summary.get("cases") or []:
        remote_label = str(item.get("remote_backend_mode") or "local_only")
        actual_prompt_token_stats = dict(item.get("actual_prompt_token_stats") or {})
        lines.append(
            "| "
            + " | ".join(
                [
                    str(item.get("case_name") or ""),
                    str(item.get("config_profile") or item.get("preset") or ""),
                    str(item.get("status") or ""),
                    str(item.get("gpu_count") or 0),
                    str(actual_prompt_token_stats.get("max") or 0),
                    remote_label,
                    "; ".join(item.get("reasons") or []) or "n/a",
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Sharp Read",
        ]
    )
    weakest = summary.get("weakest_cases") or []
    if not weakest:
        lines.append("- no benchmark case records found")
    else:
        for item in weakest[:5]:
            lines.append(
                f"- `{item.get('case_name')}` -> `{item.get('status')}`: "
                + "; ".join(item.get("reasons") or ["n/a"])
            )
    lines.append("")
    return "\n".join(lines)


def write_evidence_maturity_report(
    root_dir: str | Path,
    *,
    output_dir: str | Path,
    report_name: str = "evidence_maturity_report",
) -> Dict[str, Path]:
    summary = summarize_evidence_maturity(root_dir)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    summary_path = destination / f"{report_name}.summary.json"
    markdown_path = destination / f"{report_name}.md"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(render_evidence_maturity_markdown(summary), encoding="utf-8")
    return {
        "summary_json": summary_path,
        "markdown": markdown_path,
    }
