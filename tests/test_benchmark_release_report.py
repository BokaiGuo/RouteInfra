# SPDX-License-Identifier: Apache-2.0
"""Tests for release-facing baseline benchmark report helpers."""

from __future__ import annotations

import json

from routeinfra.benchmark.report import (
    render_release_baseline_report_markdown,
    summarize_release_baseline_report_inputs,
    write_release_baseline_report,
)


def _write_summary(
    path,
    *,
    name: str,
    framework: str,
    preset: str,
    cache_policy: str,
    schedule_policy: str,
    throughput: float,
    tokens_per_second: float,
    p50_latency_ms: float,
    p95_latency_ms: float,
    p50_ttft_ms: float,
    p50_tpot_ms: float,
    avg_matched_tokens: float,
    avg_effective_cache_hit_tokens: float,
    prefetch_timeout_ratio: float,
) -> None:
    path.write_text(
        "\n".join(
            [
                "schema_version,run_id,git_commit,warmup_applied,config_profile,config_path,name,framework,preset,model_path,dataset_path,input_len,output_len,num_samples,batch_size,cache_policy,schedule_policy,elapsed_time_s,throughput_req_per_s,tokens_per_second,prompt_tokens,output_tokens,peak_memory_gb,request_count,p50_latency_ms,p95_latency_ms,p50_ttft_ms,p50_tpot_ms,avg_matched_tokens,avg_effective_cache_hit_tokens,prefetch_timeout_ratio",
                f"2.0,run-1,deadbeef,False,research,/tmp/default.yaml,{name},{framework},{preset},/tmp/model,/tmp/data.json,6,2,4,1,{cache_policy},{schedule_policy},0.1,{throughput},{tokens_per_second},24,8,1.0,4,{p50_latency_ms},{p95_latency_ms},{p50_ttft_ms},{p50_tpot_ms},{avg_matched_tokens},{avg_effective_cache_hit_tokens},{prefetch_timeout_ratio}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def test_release_baseline_report_helpers(tmp_path):
    smoke_root = tmp_path / "smoke"
    baseline_dir = smoke_root / "baseline"
    fusion_dir = smoke_root / "fusion"
    hybrid_dir = smoke_root / "hybrid_hit"
    baseline_dir.mkdir(parents=True)
    fusion_dir.mkdir(parents=True)
    hybrid_dir.mkdir(parents=True)

    _write_summary(
        baseline_dir / "summary.csv",
        name="baseline_case",
        framework="baseline",
        preset="research",
        cache_policy="local_inmemory",
        schedule_policy="fifo",
        throughput=20.0,
        tokens_per_second=80.0,
        p50_latency_ms=10.0,
        p95_latency_ms=20.0,
        p50_ttft_ms=5.0,
        p50_tpot_ms=2.0,
        avg_matched_tokens=0.0,
        avg_effective_cache_hit_tokens=0.0,
        prefetch_timeout_ratio=0.0,
    )
    _write_summary(
        fusion_dir / "summary.csv",
        name="candidate_case",
        framework="fusion_infer",
        preset="research",
        cache_policy="local_inmemory",
        schedule_policy="fifo",
        throughput=25.0,
        tokens_per_second=100.0,
        p50_latency_ms=9.0,
        p95_latency_ms=18.0,
        p50_ttft_ms=4.5,
        p50_tpot_ms=1.8,
        avg_matched_tokens=0.0,
        avg_effective_cache_hit_tokens=0.0,
        prefetch_timeout_ratio=0.0,
    )
    _write_summary(
        hybrid_dir / "summary.csv",
        name="hybrid_case",
        framework="fusion_infer",
        preset="remote_hybrid",
        cache_policy="remote_hybrid",
        schedule_policy="fifo",
        throughput=15.0,
        tokens_per_second=60.0,
        p50_latency_ms=12.0,
        p95_latency_ms=22.0,
        p50_ttft_ms=6.0,
        p50_tpot_ms=2.5,
        avg_matched_tokens=4.0,
        avg_effective_cache_hit_tokens=4.0,
        prefetch_timeout_ratio=0.25,
    )
    (smoke_root / "comparison_fusion_vs_baseline.json").write_text(
        json.dumps(
            {
                "passed": True,
                "candidate": {"name": "candidate_case", "framework": "fusion_infer"},
                "reference": {"name": "baseline_case", "framework": "baseline"},
                "comparisons": {
                    "tokens_per_second_ratio": 1.25,
                    "throughput_req_per_s_ratio": 1.25,
                },
                "failures": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    smoke_report_dir = smoke_root / "report"
    smoke_report_dir.mkdir()
    (smoke_report_dir / "benchmark_smoke_report.md").write_text("# smoke", encoding="utf-8")

    summary = summarize_release_baseline_report_inputs(
        smoke_root_dir=smoke_root,
        baseline_summary=baseline_dir / "summary.csv",
        candidate_summary=fusion_dir / "summary.csv",
        hybrid_summary=hybrid_dir / "summary.csv",
        release_tag="v0.3.0-beta",
        owner="ai-infra",
        compared_against="v0.3.0-alpha",
        hardware="CPU smoke",
    )
    markdown = render_release_baseline_report_markdown(summary)
    outputs = write_release_baseline_report(
        smoke_root_dir=smoke_root,
        output_dir=smoke_root / "release_report",
        baseline_summary=baseline_dir / "summary.csv",
        candidate_summary=fusion_dir / "summary.csv",
        hybrid_summary=hybrid_dir / "summary.csv",
        release_tag="v0.3.0-beta",
        owner="ai-infra",
        compared_against="v0.3.0-alpha",
        hardware="CPU smoke",
    )

    assert summary["metadata"]["release_tag"] == "v0.3.0-beta"
    assert summary["smoke_gate"]["status"] == "pass"
    assert len(summary["key_metrics"]) >= 5
    assert "Release-Facing Baseline Benchmark Report" in markdown
    assert "candidate_case" in markdown
    assert "baseline_case" in markdown
    assert "v0.3.0-beta" in markdown
    assert outputs["summary_json"].exists()
    assert outputs["markdown"].exists()
