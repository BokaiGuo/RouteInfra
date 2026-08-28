# Evidence Maturity Matrix

这份表故意尖锐：它不回答“代码有没有接口”，而是回答“这个项目现在有没有资格这么说”。

## 状态定义

| 状态 | 含义 |
|---|---|
| `已经闭环` | 有文档、有实现、有测试或 CI gate，且失败会被明确暴露。 |
| `看起来闭环` | API / 配置 / 文档形态存在，但缺少真实后端、真实硬件、长上下文或压力证据。 |
| `借 mock 自证` | 主要证据来自 `mock://`、dummy model、tiny fixture、CPU smoke 或过宽阈值，只能证明语义接口，不足以证明真实收益。 |

## 尖锐结论表

| 主题 | 当前判断 | 为什么 | 已有硬证据 | 缺什么才算真正闭环 |
|---|---|---|---|---|
| 项目定位：KV cache / scheduler research framework | 已经闭环 | README / ARCHITECTURE 都明确不是生产 serving 替代品，主线收敛到 `fusion_infer + preset`。 | `README.md`, `ARCHITECTURE.md`, `routeinfra/core/presets.py` | 保持文档不重新膨胀成多引擎产品矩阵。 |
| Config contract / CLI 覆盖链 | 已经闭环 | defaults / profile / env / CLI 优先级明确，关键字段有校验。 | `tests/test_config_contract.py` | 继续把实验性参数收进稳定 contract 或明确标为 extra。 |
| Benchmark provenance / safety gate | 已经闭环 | benchmark schema v2、manifest、summary、observability、安全负向 gate 已接入。 | `routeinfra/benchmark/harness.py`, `scripts/run_benchmark_safety_gates.py`, CI workflow | 继续防止新路径绕过 dummy-result 和 remote-stub gate。 |
| Hybrid KV fault-injection 语义 | 已经闭环 | hit / partial / timeout / local-only 语义在 mock remote 下可复现。 | `docs/HYBRID_KV_CONTRACT.md`, `docs/BENCHMARK_SMOKE_MATRIX.md`, hybrid tests | 这只能证明语义，不等于证明真实远程 KV 收益。 |
| 本地 serving 主路径真实性能 | 看起来闭环 | continuous batching、paged/local KV、request metrics 都有，但 smoke 仍多为 tiny fixture / CPU / 短上下文。 | benchmark smoke artifacts, `tests/test_research_framework_mainline.py` | 真实模型、GPU、长上下文、并发矩阵、稳定基线对照。 |
| 真实 remote KV 后端集成 | 借 mock 自证 | 当前 CI 的 remote evidence 主要是 `mock://`，真实 endpoint 现在只被 safety gate 验证“不允许 stub fallback”。 | mock remote tests, safety gate | 至少一套真实 FlexKV/KV 后端集成 run，带 model config、非 mock endpoint、命中/回填/timeout 真实遥测。 |
| 多 GPU / TP / PP 路径 | 看起来闭环 | 配置字段和加载参数存在，但缺少多 GPU artifact。 | config fields, model load branch | 2+ GPU benchmark artifact，记录 `gpu_count`、TP/PP 配置、显存、吞吐和失败语义。 |
| 长上下文 / memory pressure | 看起来闭环 | 有 `max_model_len`、paged block manager 和 benchmark input_len 参数，但缺少长上下文压力报告。 | config + benchmark harness | `input_len >= 4096` 或更高的真实模型 run，含 OOM / fallback / peak memory 记录。 |
| 性能收益叙事 | 借 mock 自证 | 现有 tok/s 对比可证明“没有明显塌掉”，不能证明真实部署收益；mock/fault case 的数值不应被用于发布收益宣传。 | compare gates, smoke reports | release benchmark 必须包含真实模型、真实硬件、非 mock remote、固定 workload matrix 和置信区间/重复次数。 |
| Serving facade API 形态 | 已经闭环 | HTTP submit/poll/cancel、SSE、WebSocket、OpenAI-compatible 基础形态都有测试。 | `tests/test_serving_facade_api.py` | 继续保持它是 facade API，而不是宣传成生产 serving 系统。 |
| Serving facade 作为生产系统 | 看起来闭环 | 有 auth / tenant tag / rate limit / logging，但没有高并发、长连接、滚动升级、隔离、熔断、审计保留等证据。 | facade tests | soak test、并发压测、租户隔离测试、限流精度测试、故障注入、SLO 报告。 |
| 高 SLA / 强隔离 / 多租户治理 | 看起来闭环 | 现在只是轻量治理 hook，不是强隔离系统。 | request metadata / simple rate limit tests | per-tenant resource quota、认证授权策略、审计保留、隔离回归、压测下的降级策略。 |

## 不允许再模糊宣传的句子

- 不应说：`remote_hybrid 已证明真实远程 KV 部署收益`。
- 可以说：`remote_hybrid 的控制面语义已经在 mock/fault-injection 下闭环，真实后端收益仍需 real evidence run`。
- 不应说：`serving facade 已具备生产高 SLA 能力`。
- 可以说：`serving facade 提供研究用在线接口形态和轻量治理 hook`。
- 不应说：`benchmark smoke 证明性能领先`。
- 可以说：`benchmark smoke 证明入口、指标和关键语义没有明显回归`。

## Evidence Promotion Rule

一条能力从 `看起来闭环` 或 `借 mock 自证` 晋升为 `已经闭环`，至少需要：

- 非 dummy / 非 `.ci_*` 模型。
- 非 `mock://` 后端，除非该能力本身就是 fault-injection 语义。
- GPU hardware snapshot，且需要多 GPU 能力时 `gpu_count >= 2`。
- 长上下文能力需要 `input_len >= 4096` 或明确的长上下文 workload。
- benchmark artifact 必须包含 schema v2 provenance、request metrics、observability snapshot。
- safety gate 不允许 dummy result 或真实 remote KV stub fallback 污染结果。

标准化采集入口：

- `python scripts/run_real_evidence_benchmarks.py ...`
- 详细步骤见 `docs/REAL_EVIDENCE_RUNBOOK.md`
