# Real Evidence Runbook

这份 runbook 的目标不是“再跑一次 smoke”，而是把以下三类真实证据采集路径固定下来：

1. `real_remote_hybrid`
2. `real_multi_gpu`
3. `real_long_context`

只有这些路径跑出非 mock、非 tiny fixture、非 dummy 的 artifact，`docs/EVIDENCE_MATURITY_MATRIX.md` 里的对应行才有资格从 `看起来闭环` 或 `借 mock 自证` 晋升为 `已经闭环`。

如果你接手的是当前 `real_remote_hybrid / FlexKV / vLLM frontdoor` 的 live 调试，而不是常规 benchmark 采集，请先读：

- `docs/AGENT_HANDOFF_REAL_REMOTE_DEBUG.md`

## 标准入口

统一入口脚本：

```bash
python scripts/run_real_evidence_benchmarks.py \
  --model-path /models/your-real-model \
  --remote-hybrid-dataset-path /data/remote_hybrid.jsonl \
  --multi-gpu-dataset-path /data/multi_gpu.jsonl \
  --long-context-dataset-path /data/long_context.jsonl \
  --remote-kv-endpoint http://real-kv-host:8080 \
  --remote-kv-model-config-json '{"num_layers":32,"num_kv_heads":8,"head_size":128}'
```

如果你是在 GitHub Actions 的真实 self-hosted / GPU 机器上执行，也可以直接触发手动模板 workflow：

- `.github/workflows/real-evidence-template.yml`

建议至少填写：

- `runner_labels_json`
- `model_path`
- `remote_hybrid_dataset_path`
- `multi_gpu_dataset_path`
- `remote_kv_endpoint`
- `remote_kv_model_config_json`
- `profiles`

按 profile 独立输入：

- `real_remote_hybrid` 只吃 `remote_hybrid_dataset_path`
- `real_multi_gpu` 只吃 `multi_gpu_dataset_path`
- `real_long_context` 优先吃 `long_context_dataset_path`；留空时才退回 profile 内置 synthetic long-context 请求

可选增强项：

- `dry_run_only=true`
  只打印计划命令，不实际执行 benchmark
- `release_attach=true`
  在 run 成功后把 real evidence 结果打包并附加到指定 release
- `release_tag=<tag>`
  当 `release_attach=true` 时建议显式提供；如果 `checkout_ref=refs/tags/<tag>` 也会自动推断

默认会依次执行：

- `real_remote_hybrid`
- `real_multi_gpu`
- `real_long_context`

并把结果写到：

```text
benchmark_results/real_evidence/<timestamp>/
  ├─ real_remote_hybrid/
  │  ├─ manifest.json
  │  ├─ summary.csv
  │  ├─ observability.jsonl
  │  └─ report/
  │     ├─ observability_report.summary.json
  │     ├─ observability_report.md
  │     ├─ real_evidence_validation.summary.json
  │     └─ real_evidence_validation.md
  ├─ real_multi_gpu/
  │  ├─ manifest.json
  │  ├─ summary.csv
  │  ├─ observability.jsonl
  │  └─ report/
  │     ├─ observability_report.summary.json
  │     ├─ observability_report.md
  │     ├─ real_evidence_validation.summary.json
  │     └─ real_evidence_validation.md
  ├─ real_long_context/
  │  ├─ manifest.json
  │  ├─ summary.csv
  │  ├─ observability.jsonl
  │  └─ report/
  │     ├─ observability_report.summary.json
  │     ├─ observability_report.md
  │     ├─ real_evidence_validation.summary.json
  │     └─ real_evidence_validation.md
  ├─ report/
  │  ├─ evidence_maturity_report.summary.json
  │  └─ evidence_maturity_report.md
  └─ real_evidence_collection.plan.json
```

## Dry Run

先看命令规划而不实际执行：

```bash
python scripts/run_real_evidence_benchmarks.py \
  --model-path /models/your-real-model \
  --remote-hybrid-dataset-path /data/remote_hybrid.jsonl \
  --multi-gpu-dataset-path /data/multi_gpu.jsonl \
  --remote-kv-endpoint http://real-kv-host:8080 \
  --remote-kv-model-config-json '{"num_layers":32,"num_kv_heads":8,"head_size":128}' \
  --dry-run
```

GitHub Actions 模板 workflow 目前默认直接执行真实 run；
现在也可以直接在模板 workflow 中设置：

- `dry_run_only=true`

这样它只会输出命令规划，不会生成 artifact、上传 artifact、也不会附加到 release。

如果你确认结果需要直接挂到 release，可以设置：

- `release_attach=true`
- `release_tag=<tag>`

模板 workflow 会自动把输出根目录打包成 `real_evidence_<tag>_<run_id>.tar.gz` 并附加到该 release。

无论是真实执行还是 dry-run，这个模板 workflow 都会在 GitHub Actions Job Summary 中写出：

- `output_root`
- `evidence_maturity_report` 路径
- `dry_run_only` 状态
- artifact 上传状态
- release 附加状态

## 配置文件

标准 profile 在：

- `configs/benchmark_real_evidence.yaml`

dataset 模板和规范在：

- `docs/REAL_EVIDENCE_DATASET_SPEC.md`
- `data/templates/real_remote_hybrid.dataset.jsonl`
- `data/templates/real_multi_gpu.dataset.jsonl`
- `data/templates/real_long_context.dataset.jsonl`

release checklist 模板在：

- `docs/REAL_EVIDENCE_RELEASE_CHECKLIST_TEMPLATE.md`

### `real_remote_hybrid`

回答的问题：

- 非 `mock://` 的真实 remote KV 是否能完成 hit / fallback 主路径？
- 遥测里是否没有 dummy result / stub fallback 污染？

前置条件：

- 必须提供 `--remote-hybrid-dataset-path`
- 必须提供 `--remote-kv-endpoint`
- 必须提供 `--remote-kv-model-config-json`

### `real_multi_gpu`

回答的问题：

- TP/PP 多 GPU 配置在真实硬件上是否真的被 exercise？
- request metrics、memory 和吞吐是否在真实多 GPU 上留痕？

前置条件：

- 必须提供 `--multi-gpu-dataset-path`
- 机器应至少有 2 张 GPU

默认 profile 假设：

- `tensor_parallel_size: 2`
- `batch_sizes: [4, 8]`
- `cache_policies: [local_paged]`

### `real_long_context`

回答的问题：

- 长上下文 (`input_len=4096`, `output_len=512`) 路径在真实模型上是否稳定？
- peak memory、TTFT、TPOT、吞吐是否被真实记录？

前置条件：

- 可以不提供 `--long-context-dataset-path`，此时使用 profile 内置的 synthetic long-context 请求
- 如果你有真实长上下文数据集，建议显式传 `--long-context-dataset-path`

## Promotion Checklist

一次 real evidence run 只有满足下面条件，才有资格用于晋升证据成熟度：

- 模型不是 `.ci_*`、`dummy`、`nonexistent-*`
- remote KV 不是 `mock://`
- benchmark safety gate 没有触发
- artifact 含 `manifest.json`、`summary.csv`、`observability.jsonl`
- benchmark record provenance 已带出 `model_identity`、`gpu_topology`、`remote_backend_identity`、`remote_backend_mode`
- benchmark metrics 已带出 `actual_prompt_token_stats`
- profile 级 `real_evidence_validation.summary.json` 为 `status=pass`
- evidence report 不再把目标 profile 标为 `mock_self_proven`

进一步要求：

- `real_multi_gpu` 需要 `hardware.gpu_count >= 2`
- `real_long_context` 需要 artifact 里实际 tokenized prompt `>= 4096`

## 推荐执行顺序

1. `--dry-run` 先检查命令是否符合当前机器和后端。
2. 先跑 `real_remote_hybrid`，确认真实 remote KV 不会回落到 stub。
3. 再跑 `real_multi_gpu`，确认机器和 TP 配置匹配。
4. 最后跑 `real_long_context`，观察显存和长尾延迟。

## 常见失败解释

- `远程 KV 初始化失败并进入 stub 模式`
  说明真实 remote backend 没有接通，artifact 不应作为 real remote evidence 使用。

- `produced dummy result and is rejected`
  说明模型或运行时没有真正加载成功，benchmark 被 safety gate 拦截。

- evidence report 仍然显示 `mock_self_proven`
  说明至少还有 fixture model、mock remote、dummy result 之一存在。

- real evidence validator 失败
  说明 profile 对应的 artifact 还没有满足硬性门槛，例如：
  - `real_remote_hybrid` 仍然连到了 `mock://`
  - `real_multi_gpu` 的 `hardware.gpu_count < 2`
  - `real_long_context` 的实际 tokenized prompt 还没达到 `4096`
