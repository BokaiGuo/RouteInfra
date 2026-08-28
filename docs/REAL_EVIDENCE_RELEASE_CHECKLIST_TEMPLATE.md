# Real Evidence Release Checklist Template

这份模板用于把 real evidence run 变成 release-facing 证据，而不是一次性实验输出。

建议每次 release 复制一份，例如：

- `docs/release_notes/<tag>_real_evidence_checklist.md`

---

## Release Metadata

- release tag:
- owner:
- report date:
- git commit:
- model:
- hardware:
- benchmark output root:

## Shared Preconditions

- [ ] model 不是 `.ci_*` / `dummy` / `nonexistent-*`
- [ ] remote KV safety gate 已通过
- [ ] benchmark dummy-result safety gate 已通过
- [ ] 所有 artifact 都包含 `manifest.json` / `summary.csv` / `observability.jsonl`
- [ ] `routeinfra-evidence-report` 已生成
- [ ] evidence report 已人工复核

## Profile Matrix

| Profile | Dataset Template | Actual Dataset Path | Status | Notes |
|---|---|---|---|---|
| `real_remote_hybrid` | `data/templates/real_remote_hybrid.dataset.jsonl` |  |  |  |
| `real_multi_gpu` | `data/templates/real_multi_gpu.dataset.jsonl` |  |  |  |
| `real_long_context` | `data/templates/real_long_context.dataset.jsonl` |  |  |  |

---

## 1. `real_remote_hybrid`

### Dataset

- dataset path:
- shared-prefix group count:
- whether prompts are real workload rather than synthetic placeholders:

Checklist:

- [ ] 至少 2-3 条 request 共享真实长前缀
- [ ] 至少 1 条 low-hit / miss control request
- [ ] 同一 prefix group 的 request 使用一致 scope
- [ ] remote endpoint 不是 `mock://`

### Backend / Runtime

- remote KV endpoint:
- remote KV model config:
- observed hit / fallback / put-back behavior:

Checklist:

- [ ] 没有出现 stub fallback
- [ ] request metrics 中 `matched_tokens` 与 `effective_cache_hit_tokens` 可解释
- [ ] observability 中 timeout / fallback 行为可追踪

### Artifact Review

- artifact dir:
- summary csv:
- observability report:
- evidence maturity status:

Checklist:

- [ ] evidence report 不再标记为 `mock_self_proven`
- [ ] 关键收益或退化有文字解释
- [ ] 如果仍是 `looks_closed`，明确写出缺的真实证据

---

## 2. `real_multi_gpu`

### Dataset

- dataset path:
- short / medium / long mix:
- request count:

Checklist:

- [ ] 数据集不是 tiny fixture
- [ ] 至少覆盖 short / medium / long 三档
- [ ] 能支撑 `batch_size=4` 与 `batch_size=8`

### Hardware / Runtime

- gpu count:
- tensor parallel size:
- pipeline parallel size:
- peak memory observations:

Checklist:

- [ ] `hardware.gpu_count >= 2`
- [ ] TP / PP 配置与实际机器匹配
- [ ] 没有把单 GPU fallback 误当多 GPU evidence
- [ ] 吞吐、尾延迟、显存至少三者都有 artifact

### Artifact Review

- artifact dir:
- summary csv:
- observability report:
- evidence maturity status:

Checklist:

- [ ] evidence report 至少为 `looks_closed`
- [ ] 如果宣称多 GPU 收益，必须附带 baseline 或 previous release 对照
- [ ] 任何不稳定现象都已写进风险项

---

## 3. `real_long_context`

### Dataset

- dataset path:
- max input len:
- max output len:
- longest real sample description:

Checklist:

- [ ] 至少 1 条 `input_len >= 4096`
- [ ] 如果宣称 8k ready，至少 1 条 `input_len >= 8192`
- [ ] prompt 是真实长上下文 workload，而不是占位符

### Runtime / Resource Pressure

- peak memory:
- ttft summary:
- tpot summary:
- any OOM / fallback / offload behavior:

Checklist:

- [ ] peak memory 已记录
- [ ] TTFT / TPOT / latency 的长尾行为已分析
- [ ] 如果发生 OOM / fallback，已明确记录并解释
- [ ] 不把 synthetic short-context 结果当成长上下文证据

### Artifact Review

- artifact dir:
- summary csv:
- observability report:
- evidence maturity status:

Checklist:

- [ ] evidence report 至少为 `looks_closed`
- [ ] 如果仍未闭环，缺口写清楚是数据集、硬件还是 runtime 问题

---

## Cross-Profile Sharp Questions

- [ ] 哪些能力已经从 `mock_self_proven` 升级？
- [ ] 哪些能力仍然只是 `looks_closed`？
- [ ] 哪些 release-facing 结论仍然不能说？
- [ ] 哪些风险必须在 release note 中显式声明？

## Final Release Decision

- recommendation:
  `ship` / `ship_with_known_risks` / `do_not_ship`
- rationale:

## Follow-up

- [ ] release benchmark artifacts attached
- [ ] evidence maturity report attached
- [ ] roadmap updated
- [ ] remaining gaps assigned
