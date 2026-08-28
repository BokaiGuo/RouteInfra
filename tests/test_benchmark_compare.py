# SPDX-License-Identifier: Apache-2.0
"""Tests for benchmark comparison helpers."""

from __future__ import annotations

from pathlib import Path

from routeinfra.benchmark.compare import (
    BenchmarkComparisonConfig,
    compare_summary_files,
    save_comparison_report,
)


def _write_summary(path: Path, *, name: str, framework: str, throughput: float, tokens_per_second: float, prompt_tokens: int) -> None:
    path.write_text(
        "\n".join(
            [
                "schema_version,run_id,git_commit,warmup_applied,name,framework,preset,model_path,dataset_path,input_len,output_len,num_samples,batch_size,cache_policy,schedule_policy,elapsed_time_s,throughput_req_per_s,tokens_per_second,prompt_tokens,output_tokens,peak_memory_gb,p50_latency_ms,p95_latency_ms,p99_latency_ms,p50_ttft_ms,p95_ttft_ms,p99_ttft_ms,p50_tpot_ms,p95_tpot_ms,p99_tpot_ms",
                f"2.0,run-1,deadbeef,False,{name},{framework},research,/tmp/model,,4,2,4,2,local_inmemory,fifo,0.1,{throughput},{tokens_per_second},{prompt_tokens},8,,,,,,,,,,",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def test_compare_summary_files_passes_when_ratios_meet_threshold(tmp_path):
    candidate = tmp_path / "candidate.csv"
    reference = tmp_path / "reference.csv"
    _write_summary(candidate, name="fusion", framework="fusion_infer", throughput=60.0, tokens_per_second=300.0, prompt_tokens=16)
    _write_summary(reference, name="baseline", framework="baseline", throughput=50.0, tokens_per_second=200.0, prompt_tokens=16)

    report = compare_summary_files(
        candidate,
        reference,
        config=BenchmarkComparisonConfig(
            min_tokens_per_second_ratio=0.5,
            min_throughput_ratio=0.5,
            require_matching_prompt_tokens=True,
        ),
    )

    assert report["passed"] is True
    assert report["comparisons"]["tokens_per_second_ratio"] == 1.5
    assert report["comparisons"]["throughput_req_per_s_ratio"] == 1.2


def test_compare_summary_files_fails_when_candidate_regresses(tmp_path):
    candidate = tmp_path / "candidate.csv"
    reference = tmp_path / "reference.csv"
    report_path = tmp_path / "comparison.json"
    _write_summary(candidate, name="fusion", framework="fusion_infer", throughput=10.0, tokens_per_second=30.0, prompt_tokens=12)
    _write_summary(reference, name="baseline", framework="baseline", throughput=50.0, tokens_per_second=200.0, prompt_tokens=16)

    report = compare_summary_files(
        candidate,
        reference,
        config=BenchmarkComparisonConfig(
            min_tokens_per_second_ratio=0.5,
            min_throughput_ratio=0.5,
            require_matching_prompt_tokens=True,
        ),
    )
    save_comparison_report(report, report_path)

    assert report["passed"] is False
    assert len(report["failures"]) == 3
    assert report_path.exists()
