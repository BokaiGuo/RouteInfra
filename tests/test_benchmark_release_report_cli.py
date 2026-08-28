# SPDX-License-Identifier: Apache-2.0
"""Tests for the release baseline benchmark report CLI wrapper."""

from __future__ import annotations

import json

from routeinfra.examples.benchmark_release_report import main


def test_benchmark_release_report_cli_generates_outputs(tmp_path, monkeypatch, capsys):
    smoke_root = tmp_path / "smoke"
    baseline_dir = smoke_root / "baseline"
    candidate_dir = smoke_root / "fusion"
    baseline_dir.mkdir(parents=True)
    candidate_dir.mkdir(parents=True)

    summary_header = (
        "schema_version,run_id,git_commit,warmup_applied,config_profile,config_path,name,framework,preset,"
        "model_path,dataset_path,input_len,output_len,num_samples,batch_size,cache_policy,schedule_policy,"
        "elapsed_time_s,throughput_req_per_s,tokens_per_second,prompt_tokens,output_tokens,peak_memory_gb,"
        "request_count,p50_latency_ms,p95_latency_ms,p50_ttft_ms,p50_tpot_ms,avg_matched_tokens,"
        "avg_effective_cache_hit_tokens,prefetch_timeout_ratio"
    )
    baseline_dir.joinpath("summary.csv").write_text(
        "\n".join(
            [
                summary_header,
                "2.0,run-1,deadbeef,False,research,/tmp/default.yaml,baseline_case,baseline,research,/tmp/model,/tmp/data.json,6,2,4,1,local_inmemory,fifo,0.1,20.0,80.0,24,8,1.0,4,10.0,20.0,5.0,2.0,0.0,0.0,0.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    candidate_dir.joinpath("summary.csv").write_text(
        "\n".join(
            [
                summary_header,
                "2.0,run-1,deadbeef,False,research,/tmp/default.yaml,candidate_case,fusion_infer,research,/tmp/model,/tmp/data.json,6,2,4,1,local_inmemory,fifo,0.1,25.0,100.0,24,8,1.0,4,9.0,18.0,4.0,1.8,0.0,0.0,0.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (smoke_root / "comparison_fusion_vs_baseline.json").write_text(
        json.dumps(
            {
                "passed": True,
                "candidate": {"name": "candidate_case", "framework": "fusion_infer"},
                "reference": {"name": "baseline_case", "framework": "baseline"},
                "comparisons": {"tokens_per_second_ratio": 1.25, "throughput_req_per_s_ratio": 1.25},
                "failures": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    output_dir = tmp_path / "release_report"

    monkeypatch.setattr(
        "sys.argv",
        [
            "routeinfra-benchmark-release-report",
            str(smoke_root),
            "--baseline-summary",
            str(baseline_dir / "summary.csv"),
            "--candidate-summary",
            str(candidate_dir / "summary.csv"),
            "--release-tag",
            "v0.3.0-beta",
            "--output-dir",
            str(output_dir),
            "--report-name",
            "release",
        ],
    )

    exit_code = main()
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "release.summary.json" in captured.out
    assert (output_dir / "release.summary.json").exists()
    assert (output_dir / "release.md").exists()
