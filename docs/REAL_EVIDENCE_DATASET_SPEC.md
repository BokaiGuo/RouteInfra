# Real Evidence Dataset Spec

这份文档定义三类 real evidence profile 对应的数据集模板和最小字段规范。

模板文件：

- `data/templates/real_remote_hybrid.dataset.jsonl`
- `data/templates/real_multi_gpu.dataset.jsonl`
- `data/templates/real_long_context.dataset.jsonl`

这些文件是 **template**，不是最终 benchmark fixture。

含义：

- 可以直接复制后改成你的真实数据集
- 字段格式已经和 `routeinfra.core.data.load_requests_from_file()` 兼容
- `prompt` 默认是占位字符串，真正跑 real evidence 前必须替换成真实 workload

## 通用字段

每行一个 JSON object，推荐字段如下：

| 字段 | 必填 | 含义 |
|---|---|---|
| `request_id` | 建议 | 稳定 request id，便于关联 request metrics 和 observability |
| `prompt` | 是 | 真实 prompt 内容；模板里先用占位符 |
| `input_len` | 是 | 目标输入 token 长度，用于 benchmark provenance 和 workload labeling |
| `output_len` | 是 | 目标输出 token 长度 |
| `metadata.profile` | 建议 | 对应 real evidence profile 名 |
| `metadata.notes` | 建议 | 说明该样本为什么存在 |
| `metadata.expected_behavior` | 建议 | 说明希望观察到的行为 |

兼容说明：

- `.json`, `.jsonl`, `.ndjson` 都可用
- `input_len` 也可以写成 `prompt_len`
- `output_len` 也可以写成 `max_new_tokens`
- `request_id` 也可以写成 `id`

## Profile 1: `real_remote_hybrid`

模板文件：

- `data/templates/real_remote_hybrid.dataset.jsonl`

目标：

- 证明真实 remote KV backend 不是 `mock://`
- 证明 shared prefix / fallback / put-back 相关路径在真实 prompt 上能被 exercise

建议数据集特征：

- 至少 4 条 request
- 至少 2-3 条 request 共享明显长前缀
- 至少 1 条 request 作为低命中或 miss control
- 同一组 shared prefix request 应保持相同 `metadata.scope`

推荐附加 metadata：

- `scope`
- `prefix_group`
- `expected_behavior`

最小通过标准：

- 结果 artifact 中 remote endpoint 不是 `mock://`
- evidence report 不再把该 run 标为 `mock_self_proven`
- request metrics 中 `matched_tokens` / `effective_cache_hit_tokens` 有可解释差异

## Profile 2: `real_multi_gpu`

模板文件：

- `data/templates/real_multi_gpu.dataset.jsonl`

目标：

- 证明 TP / PP 或多 GPU 配置在真实 workload 上被 exercise
- 记录 steady-state throughput、显存、尾延迟

建议数据集特征：

- 至少 8 条 request
- 覆盖 short / medium / long 三档 workload
- 同一批数据既能用于 `batch_size=4` 也能用于 `batch_size=8`

推荐附加 metadata：

- `workload_bucket`
- `expected_behavior`

最小通过标准：

- `hardware.gpu_count >= 2`
- summary / manifest / observability 三件套齐全
- 至少一条 medium 或 long request 在真实多 GPU 机器上留下 artifact

## Profile 3: `real_long_context`

模板文件：

- `data/templates/real_long_context.dataset.jsonl`

目标：

- 证明长上下文路径在真实模型和真实硬件上可跑
- 记录 TTFT、TPOT、peak memory、长尾延迟

建议数据集特征：

- 至少 2 条 `input_len >= 4096`
- 至少 1 条 `input_len >= 6144`
- 条件允许时至少 1 条 `input_len >= 8192`

推荐附加 metadata：

- `context_bucket`
- `expected_pressure`

最小通过标准：

- 至少一条 artifact 的 `input_len >= 4096`
- 如果宣称 8k ready，必须有 `input_len >= 8192` 的真实 artifact
- 结果里能看到真实 peak memory / latency 变化，而不是只有 smoke ratio

## 使用方式

推荐流程：

1. 复制模板文件到你的真实数据目录。
2. 用真实 prompt 替换占位 `prompt`。
3. 保留 `request_id`、`input_len`、`output_len` 和关键 metadata。
4. 再通过 `python scripts/run_real_evidence_benchmarks.py ...` 运行。

## 不建议的做法

- 直接拿模板占位 prompt 跑 real evidence，并把结果当成真实性能结论。
- 把 `input_len` 写成 4096，但实际 prompt 只有几十个 token。
- 用 `mock://` remote endpoint 生成的 artifact 去宣称真实 remote KV 收益。
