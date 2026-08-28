# SPDX-License-Identifier: Apache-2.0
"""Tests for the benchmark smoke report CLI wrapper."""

from __future__ import annotations

import json

from routeinfra.examples.benchmark_report import main


def test_benchmark_report_cli_generates_outputs(tmp_path, monkeypatch, capsys):
    root_dir = tmp_path / "smoke"
    case_dir = root_dir / "fusion"
    case_dir.mkdir(parents=True)
    (case_dir / "summary.csv").write_text(
        "\n".join(
            [
                "schema_version,run_id,git_commit,warmup_applied,config_profile,config_path,name,framework,preset,model_path,dataset_path,input_len,output_len,num_samples,batch_size,cache_policy,schedule_policy,elapsed_time_s,throughput_req_per_s,tokens_per_second,prompt_tokens,output_tokens,peak_memory_gb,request_count,p50_latency_ms,avg_matched_tokens,avg_effective_cache_hit_tokens,prefetch_attempt_count,prefetch_timeout_count",
                "2.0,run-1,deadbeef,False,research,/tmp/default.yaml,fusion_case,fusion_infer,research,/tmp/model,/tmp/data.json,6,2,4,1,local_inmemory,fifo,0.1,20.0,80.0,24,8,,4,10.0,0.0,0.0,0,0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (root_dir / "comparison_fusion_vs_baseline.json").write_text(
        json.dumps(
            {
                "passed": True,
                "candidate": {"name": "fusion_case", "framework": "fusion_infer"},
                "reference": {"name": "baseline_case", "framework": "baseline"},
                "comparisons": {"tokens_per_second_ratio": 1.1, "throughput_req_per_s_ratio": 1.2},
                "failures": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    output_dir = tmp_path / "report"

    monkeypatch.setattr(
        "sys.argv",
        [
            "routeinfra-benchmark-report",
            str(root_dir),
            "--output-dir",
            str(output_dir),
            "--report-name",
            "smoke",
        ],
    )

    exit_code = main()
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "smoke.summary.json" in captured.out
    assert (output_dir / "smoke.summary.json").exists()
    assert (output_dir / "smoke.md").exists()
