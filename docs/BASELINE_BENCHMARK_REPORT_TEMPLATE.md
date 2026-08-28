# Release-Facing Baseline Benchmark Report Template

## Purpose

这份模板用于发布版本时的 `baseline vs fusion_infer` 基准报告。

它和 `docs/BENCHMARK_SMOKE_MATRIX.md` 的职责不同：

- smoke matrix:
  用于 CI 中的 correctness / regression gate
- release benchmark report:
  用于对外或对项目维护者解释“这一版到底变好了还是变差了”

换句话说：

- smoke gate 回答 “有没有明显塌掉”
- release report 回答 “这一版相比基线到底改善了什么、退化了什么、证据是否足够”

## Scaffold Generation

仓库现在提供了一个 CLI 脚手架，可以基于 smoke outputs 和选定的 summary.csv 预填一份 release report：

```bash
routeinfra-benchmark-release-report \
  benchmark_results/smoke \
  --baseline-summary benchmark_results/smoke/baseline/summary.csv \
  --candidate-summary benchmark_results/smoke/fusion/summary.csv \
  --hybrid-summary benchmark_results/smoke/hybrid_hit/summary.csv \
  --release-tag v0.3.0-beta \
  --owner ai-infra \
  --compared-against v0.3.0-alpha
```

它会生成：

- `<output>/release_baseline_report.summary.json`
- `<output>/release_baseline_report.md`

默认自动化入口是：

- `.github/workflows/release-benchmark-report.yml`

注意：

- CLI 只负责预填 metadata、smoke gate 状态、配置表和 key metrics table
- 结论、风险、发布建议等内容仍然需要人工判断和补写

## Report Metadata

- release tag:
- report date:
- owner:
- git commit:
- compared against:
- hardware:
- model:
- config path / profile:

## Executive Summary

用 3-6 句总结以下内容：

- 本次版本的主线目标
- baseline 与 candidate 的总体结论
- 最大收益点
- 最大风险点
- 是否建议发布

## Gate Status

先写 smoke gate 结果，再写 release benchmark 结果。

### Smoke Gate

- CI smoke matrix status:
- failed smoke comparisons:
- notes:

### Release Benchmark Scope

- benchmark matrix id:
- run_id:
- compared runs:
- whether results are reproducible:

## Questions This Report Answers

建议明确写出本报告希望回答的 3-5 个问题，例如：

- `fusion_infer` 主线是否相对 baseline 保持正收益？
- request latency / TTFT / TPOT 的变化方向是什么？
- hybrid KV 的收益是否仍然成立？
- fault-injection 场景下是否出现不可接受退化？

## Compared Configurations

| Label | Framework / Preset | Cache Policy | Schedule Policy | Notes |
|---|---|---|---|---|
| `baseline` |  |  |  |  |
| `candidate` |  |  |  |  |
| `hybrid reference` |  |  |  |  |

## Workload Matrix

把这次 release 报告真正使用的 benchmark case 写清楚。

| Case | Input Len | Output Len | Request Count | Concurrency | Why It Exists |
|---|---:|---:|---:|---:|---|
| `mainline_short` |  |  |  |  |  |
| `mainline_medium` |  |  |  |  |  |
| `hybrid_hit` |  |  |  |  |  |
| `hybrid_fault_timeout` |  |  |  |  |  |

## Key Metrics Table

至少覆盖以下指标：

- `throughput_req_per_s`
- `tokens_per_second`
- `p50 / p95 / p99 latency`
- `p50 / p95 / p99 ttft`
- `p50 / p95 / p99 tpot`
- `avg_matched_tokens`
- `avg_effective_cache_hit_tokens`
- `prefetch_timeout_ratio`
- `peak_memory_gb`

| Metric | Baseline | Candidate | Delta | Interpretation |
|---|---:|---:|---:|---|
| throughput_req_per_s |  |  |  |  |
| tokens_per_second |  |  |  |  |
| p50 latency ms |  |  |  |  |
| p95 latency ms |  |  |  |  |
| p50 ttft ms |  |  |  |  |
| p50 tpot ms |  |  |  |  |
| peak_memory_gb |  |  |  |  |

## Main Findings

### 1. Mainline Serving

- what improved:
- what regressed:
- what stayed flat:

### 2. Hybrid KV Path

- remote hit result:
- local fallback result:
- put-back / second-hit result:
- fault-injection result:

### 3. Telemetry / Observability Confidence

- request metrics completeness:
- observability export completeness:
- whether anomalies were observed:

## Regressions And Risks

只写真正影响发布判断的内容。

| Risk | Severity | Evidence | Mitigation / Follow-up |
|---|---|---|---|
|  |  |  |  |

## Methodology Notes

记录这次报告的实验条件，避免后续无法复现。

- warmup strategy:
- random seed:
- dataset source:
- device / dtype:
- offline / online dependencies:
- whether mock remote KV was used:

## Artifacts

把本次报告所依赖的 artifacts 列完整：

- benchmark output root:
- summary csv:
- manifest json:
- comparison json:
- observability jsonl:
- smoke report markdown:

## Release Decision

- recommendation:
  `ship` / `ship_with_known_risks` / `do_not_ship`
- rationale:

## Follow-up Checklist

- [ ] smoke gate artifacts attached
- [ ] release benchmark artifacts attached
- [ ] baseline comparison reviewed
- [ ] regressions triaged
- [ ] roadmap / changelog updated if needed
