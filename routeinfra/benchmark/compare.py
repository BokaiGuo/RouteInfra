# SPDX-License-Identifier: Apache-2.0
"""Comparison helpers for benchmark summary outputs."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class BenchmarkComparisonConfig:
    """Thresholds for comparing a candidate benchmark row to a reference row."""

    min_tokens_per_second_ratio: float = 0.50
    min_throughput_ratio: float = 0.50
    require_matching_prompt_tokens: bool = True


def load_summary_rows(summary_path: Path | str) -> List[Dict[str, str]]:
    """Load rows from a benchmark summary CSV."""
    path = Path(summary_path)
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _select_row(
    rows: List[Dict[str, str]],
    case_name: Optional[str] = None,
) -> Dict[str, str]:
    if not rows:
        raise ValueError("summary.csv 中没有可比较的记录")
    if case_name is None:
        return rows[0]
    for row in rows:
        if row.get("name") == case_name:
            return row
    raise ValueError(f"未在 summary.csv 中找到 case: {case_name}")


def _as_float(row: Dict[str, str], key: str) -> Optional[float]:
    raw = row.get(key)
    if raw in (None, ""):
        return None
    return float(raw)


def _as_int(row: Dict[str, str], key: str) -> Optional[int]:
    raw = row.get(key)
    if raw in (None, ""):
        return None
    return int(float(raw))


def compare_summary_files(
    candidate_summary: Path | str,
    reference_summary: Path | str,
    *,
    candidate_case: Optional[str] = None,
    reference_case: Optional[str] = None,
    config: Optional[BenchmarkComparisonConfig] = None,
) -> Dict[str, Any]:
    """Compare one candidate summary row against one reference summary row."""
    cfg = config or BenchmarkComparisonConfig()
    candidate_row = _select_row(load_summary_rows(candidate_summary), candidate_case)
    reference_row = _select_row(load_summary_rows(reference_summary), reference_case)

    candidate_tps = _as_float(candidate_row, "tokens_per_second")
    reference_tps = _as_float(reference_row, "tokens_per_second")
    candidate_thr = _as_float(candidate_row, "throughput_req_per_s")
    reference_thr = _as_float(reference_row, "throughput_req_per_s")
    candidate_prompt_tokens = _as_int(candidate_row, "prompt_tokens")
    reference_prompt_tokens = _as_int(reference_row, "prompt_tokens")

    failures: List[str] = []
    comparisons: Dict[str, Any] = {}

    if candidate_tps is None or reference_tps is None or reference_tps <= 0:
        failures.append("tokens_per_second 无法比较")
    else:
        ratio = candidate_tps / reference_tps
        comparisons["tokens_per_second_ratio"] = ratio
        if ratio < cfg.min_tokens_per_second_ratio:
            failures.append(
                "tokens_per_second ratio below threshold: "
                f"{ratio:.4f} < {cfg.min_tokens_per_second_ratio:.4f}"
            )

    if candidate_thr is None or reference_thr is None or reference_thr <= 0:
        failures.append("throughput_req_per_s 无法比较")
    else:
        ratio = candidate_thr / reference_thr
        comparisons["throughput_req_per_s_ratio"] = ratio
        if ratio < cfg.min_throughput_ratio:
            failures.append(
                "throughput_req_per_s ratio below threshold: "
                f"{ratio:.4f} < {cfg.min_throughput_ratio:.4f}"
            )

    if cfg.require_matching_prompt_tokens:
        comparisons["candidate_prompt_tokens"] = candidate_prompt_tokens
        comparisons["reference_prompt_tokens"] = reference_prompt_tokens
        if candidate_prompt_tokens != reference_prompt_tokens:
            failures.append(
                "prompt_tokens mismatch: "
                f"{candidate_prompt_tokens} != {reference_prompt_tokens}"
            )

    return {
        "passed": not failures,
        "candidate": {
            "name": candidate_row.get("name"),
            "framework": candidate_row.get("framework"),
            "summary_path": str(Path(candidate_summary)),
        },
        "reference": {
            "name": reference_row.get("name"),
            "framework": reference_row.get("framework"),
            "summary_path": str(Path(reference_summary)),
        },
        "thresholds": {
            "min_tokens_per_second_ratio": cfg.min_tokens_per_second_ratio,
            "min_throughput_ratio": cfg.min_throughput_ratio,
            "require_matching_prompt_tokens": cfg.require_matching_prompt_tokens,
        },
        "comparisons": comparisons,
        "failures": failures,
    }


def save_comparison_report(report: Dict[str, Any], output_path: Path | str) -> Path:
    """Persist a comparison report as JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
