# Benchmark Smoke Matrix

## Purpose

这份文档定义当前默认进入 CI 的 benchmark smoke / regression matrix。

它的职责不是给出最终性能结论，而是回答两类问题：

- 主线是否出现明显回退
- hybrid KV 的关键 fault-injection 语义是否仍然成立

## Layering

这份 smoke matrix 不是 release benchmark report 的替代品。

建议固定分成两层：

- `smoke gate`
  见本文件，用于 CI 中的 correctness / regression gate
- `release-facing baseline report`
  模板见 `docs/BASELINE_BENCHMARK_REPORT_TEMPLATE.md`，用于发布时解释 baseline、candidate、hybrid path 的真实收益与风险

边界建议如下：

- smoke gate:
  回答 “有没有明显塌掉”
- release report:
  回答 “这一版为什么值得发，或者为什么还不能发”

另外建议固定保留两条负向 safety smoke gate：

- `real remote KV must fail on stub fallback`
- `benchmark must fail on dummy result`

这两条 gate 的目标不是比较性能，而是防止 infra 证据链被静默降级污染。

仓库内复用脚本：

- `python scripts/run_benchmark_safety_gates.py --model-path .ci_tiny_model --dataset data/benchmark_smoke_shared.json`

smoke 结果只证明 correctness / regression，不证明真实部署收益。证据成熟度审计见：

- `docs/EVIDENCE_MATURITY_MATRIX.md`
- `routeinfra-evidence-report benchmark_results/smoke`

## Shared Setup

所有 smoke case 共享以下固定条件：

- model fixture: `.ci_tiny_model`
- dataset: `data/benchmark_smoke_shared.json`
- request count: `4`
- concurrency: `1`
- schedule policy: `fifo`
- output: `manifest.json` + `summary.csv` + `observability.jsonl`

设计原则：

- 固定共享前缀数据集，避免随机输入导致波动
- 优先验证语义闭环，而不是追求绝对性能数字
- compare gate 只拦截“明显塌掉”的回归

## Case Matrix

| Case | Path | What It Proves | Expected Summary Signals |
|---|---|---|---|
| `baseline` | HF baseline + `local_inmemory` | 给主线提供最低可比较基线 | 作为 `fusion` 参考，不要求 hybrid 指标 |
| `fusion` | `fusion_infer + research + local_inmemory` | 主线本地路径没有明显退化 | 作为 `hybrid_hit` 参考 |
| `hybrid_hit` | `remote_hybrid + mock://... mode=hit` | 远程命中路径可用 | `prefetch_attempt_count=4`, `prefetch_timeout_count=0`, `avg_effective_cache_hit_tokens=4.0` |
| `hybrid_partial` | `remote_hybrid + mock://... mode=partial` | `effective_len` 真正生效，不把 `matched_len` 误当命中长度 | `prefetch_attempt_count=4`, `prefetch_timeout_count=0`, `avg_matched_tokens=4.0`, `avg_effective_cache_hit_tokens=2.0` |
| `hybrid_timeout_fallback` | `remote_hybrid + mock://... mode_sequence=hit,timeout` | 远程超时后仍能走 local fallback，并保留 timeout telemetry | `prefetch_attempt_count=4`, `prefetch_timeout_count>=1`, `avg_matched_tokens=4.0`, `avg_effective_cache_hit_tokens=4.0` |
| `hybrid_local_only` | `remote_hybrid + mock://... mode=miss` | remote miss 时本地 warmup / local-only hit 可接管，不触发 remote prefetch | `prefetch_attempt_count=0`, `prefetch_timeout_count=0`, `avg_matched_tokens=4.0`, `avg_effective_cache_hit_tokens=4.0` |
| `hybrid_mixed_partial_timeout` | `remote_hybrid + mock://... mode_sequence=partial,timeout` | partial-hit 后再 timeout fallback 的组合场景仍维持正确指标面 | `prefetch_attempt_count=4`, `prefetch_timeout_count>=1`, `avg_matched_tokens=4.0`, `avg_effective_cache_hit_tokens=2.0` |

## Compare Gates

当前 compare gate 只做 ratio floor，不做“谁必须更快”的强假设。

| Candidate | Reference | Gate |
|---|---|---|
| `fusion` | `baseline` | `tokens/s >= 0.50x`, `throughput >= 0.50x` |
| `hybrid_hit` | `fusion` | `tokens/s >= 0.20x`, `throughput >= 0.20x` |
| `hybrid_partial` | `hybrid_hit` | `tokens/s >= 0.05x`, `throughput >= 0.05x` |
| `hybrid_timeout_fallback` | `hybrid_hit` | `tokens/s >= 0.05x`, `throughput >= 0.05x` |
| `hybrid_local_only` | `hybrid_hit` | `tokens/s >= 0.05x`, `throughput >= 0.05x` |
| `hybrid_mixed_partial_timeout` | `hybrid_partial` | `tokens/s >= 0.05x`, `throughput >= 0.05x` |

这些阈值故意比较宽松，原因是：

- smoke matrix 主要是 correctness / regression gate
- hybrid fault-injection case 的目的是保语义，不是跑赢正常 hit case
- 真正的性能判断应由后续更完整的 benchmark report 承担

## Metric Interpretation

这套 smoke matrix 当前主要盯四类指标：

- `prefetch_attempt_count`
- `prefetch_timeout_count`
- `avg_matched_tokens`
- `avg_effective_cache_hit_tokens`

解释：

- `prefetch_attempt_count` 用来区分 remote path 和 local-only path
- `prefetch_timeout_count` 用来确认 timeout telemetry 没被 fallback 吞掉
- `avg_matched_tokens` 反映候选 prefix 匹配长度
- `avg_effective_cache_hit_tokens` 反映真正进入 decode-only / fallback 的有效长度

## Artifact Layout

CI 输出落在：

- `benchmark_results/smoke/<case>/manifest.json`
- `benchmark_results/smoke/<case>/summary.csv`
- `benchmark_results/smoke/<case>/observability.jsonl`
- `benchmark_results/smoke/<case>/report/`

compare 输出落在：

- `benchmark_results/smoke/comparison_fusion_vs_baseline.json`
- `benchmark_results/smoke/comparison_hybrid_hit_vs_fusion.json`
- `benchmark_results/smoke/comparison_hybrid_partial_vs_hit.json`
- `benchmark_results/smoke/comparison_hybrid_timeout_vs_hit.json`
- `benchmark_results/smoke/comparison_hybrid_local_only_vs_hit.json`
- `benchmark_results/smoke/comparison_hybrid_mixed_vs_partial.json`

## Update Rule

只有在以下情况才应该修改这份矩阵：

- 主线路径发生了结构性变化
- hybrid contract 扩展了新的关键分支
- compare gate 的 floor 已经无法反映“明显回退”

如果只是临时实验，不要直接改默认 smoke matrix。
