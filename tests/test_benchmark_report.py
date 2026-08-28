# SPDX-License-Identifier: Apache-2.0
"""Tests for benchmark smoke report helpers."""

from __future__ import annotations

import json

from routeinfra.benchmark.report import (
    render_benchmark_smoke_markdown,
    summarize_benchmark_smoke_outputs,
    write_benchmark_smoke_report,
)


def _write_summary(path, *, name: str, framework: str, preset: str, cache_policy: str, tokens_per_second: float,
                   throughput: float, matched: float, effective: float, attempts: int, timeouts: int) -> None:
    path.write_text(
        "\n".join(
            [
                "schema_version,run_id,git_commit,warmup_applied,config_profile,config_path,name,framework,preset,model_path,dataset_path,input_len,output_len,num_samples,batch_size,cache_policy,schedule_policy,elapsed_time_s,throughput_req_per_s,tokens_per_second,prompt_tokens,output_tokens,peak_memory_gb,request_count,p50_latency_ms,avg_matched_tokens,avg_effective_cache_hit_tokens,prefetch_attempt_count,prefetch_timeout_count",
                f"2.0,run-1,deadbeef,False,research,/tmp/default.yaml,{name},{framework},{preset},/tmp/model,/tmp/data.json,6,2,4,1,{cache_policy},fifo,0.1,{throughput},{tokens_per_second},24,8,,4,10.0,{matched},{effective},{attempts},{timeouts}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def test_benchmark_smoke_report_helpers(tmp_path):
    root_dir = tmp_path / "smoke"
    baseline_dir = root_dir / "baseline"
    hybrid_dir = root_dir / "hybrid_hit"
    baseline_dir.mkdir(parents=True)
    hybrid_dir.mkdir(parents=True)

    _write_summary(
        baseline_dir / "summary.csv",
        name="baseline_case",
        framework="baseline",
        preset="research",
        cache_policy="local_inmemory",
        tokens_per_second=80.0,
        throughput=20.0,
        matched=0.0,
        effective=0.0,
        attempts=0,
        timeouts=0,
    )
    _write_summary(
        hybrid_dir / "summary.csv",
        name="hybrid_case",
        framework="fusion_infer",
        preset="remote_hybrid",
        cache_policy="remote_hybrid",
        tokens_per_second=120.0,
        throughput=25.0,
        matched=4.0,
        effective=4.0,
        attempts=4,
        timeouts=0,
    )
    (root_dir / "comparison_hybrid_hit_vs_fusion.json").write_text(
        json.dumps(
            {
                "passed": True,
                "candidate": {"name": "hybrid_case", "framework": "fusion_infer"},
                "reference": {"name": "baseline_case", "framework": "baseline"},
                "comparisons": {
                    "tokens_per_second_ratio": 1.5,
                    "throughput_req_per_s_ratio": 1.25,
                },
                "failures": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    summary = summarize_benchmark_smoke_outputs(root_dir)
    markdown = render_benchmark_smoke_markdown(summary)
    outputs = write_benchmark_smoke_report(root_dir, output_dir=root_dir / "report")

    assert summary["case_count"] == 2
    assert summary["comparison_count"] == 1
    assert summary["failed_comparison_count"] == 0
    assert "Benchmark Smoke Report" in markdown
    assert "hybrid_hit" in markdown
    assert "1.50" in markdown
    assert outputs["summary_json"].exists()
    assert outputs["markdown"].exists()
