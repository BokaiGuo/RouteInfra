# Attention-block Graph lifecycle gate
# Attention block Graph 生命周期门禁

## First-principles question / 第一性原理问题

Before comparing feedback policies, the action menu must contain meaningful
choices. A graph capture is worthwhile only when repeated execution savings
repay the one-time capture cost, while the selected action still passes
correctness, latency, and memory gates. The experimental unit is therefore a
resident process lifetime, not an isolated trace.

比较反馈策略前，动作菜单必须确实存在有价值和应当停止的选择。Graph 捕获只有在
重复执行节省足以偿还一次性捕获成本、且正确性/时延/显存门禁均通过时才值得。
因此实验单位是常驻进程生命周期，而不是孤立的一段 trace。

## Frozen protocol / 冻结协议

- GPU: NVIDIA GeForce RTX 5060 Ti; PyTorch 2.8.0+cu128 / CUDA 12.8.
- Keep the attention implementation fixed: LayerNorm, QKV projection, causal
  Flash SDPA, output projection, residual.
- Compare `eager`, `fixed` (capture one calibration-selected shape before the
  lifetime), and `on_demand` (capture after two consecutive target-shape
  requests; evict after the configured idle gap).
- Each worker process executes the same trace distribution eight times.
  Capture is charged once for `fixed`; an inline capture is charged in the
  lifetime and to the request that triggers it for `on_demand`.
- Each trace family has three shapes and equal marginal counts. `clustered`
  and `spread` siblings have the same shape histogram and request count but
  different order.
- Four shape families × two orderings × three seeds = 24 paired scenarios;
  family 0 is calibration-only, families 1–3 are held out. All three actions
  run in separate processes, with action order shuffled per scenario.
- Math SDPA is the reference. Both input banks for every shape are checked
  against it before timing; graph replay is also checked with dirty/replaced
  input buffers.
- Preregistered screening limits: 20 ms p99 service proxy and at most 16 MiB
  capture allocation. Capture-triggering request latency is checked separately
  so rare inline captures cannot disappear below the aggregate p99 threshold.
- Primary measurement is paired lifecycle wall time, including dispatch,
  input copies, synchronization and capture exactly once. Prefix net value is
  `sum(eager trace wall) - sum(candidate trace wall) - one-time capture`.

Runner and immutable raw receipts:

- Runner: [run_cuda_attention_block_probe_gate.py](/home/gbk/code/AI_Framework/scripts/run_cuda_attention_block_probe_gate.py)
- Policy audit: [audit_cuda_attention_lifetime_policy.py](/home/gbk/code/AI_Framework/scripts/audit_cuda_attention_lifetime_policy.py)
- Raw run: [protocol.json](/home/gbk/code/AI_Framework/benchmark_results/cuda-attention-block-probe-gate-20261204-v5/protocol.json), [summary.json](/home/gbk/code/AI_Framework/benchmark_results/cuda-attention-block-probe-gate-20261204-v5/summary.json)
- Frozen calibration audit: [lifetime-policy-audit.json](/home/gbk/code/AI_Framework/benchmark_results/cuda-attention-block-probe-gate-20261204-v5/lifetime-policy-audit.json)

## Results / 结果

All 72 worker runs passed correctness preflight. The run covered 995,328
measured block invocations; 96 requests triggered inline captures. This is
synthetic single-process GPU execution, not a real serving trace.

72 个 worker 均通过正确性预检；共测量 995,328 次 block 执行，其中 96 个请求触发
了在线捕获。这是合成的单进程 GPU 执行，不是真实 serving trace。

| Action | Gate pass | Net-positive at 8 trace reuses | Mean paired net saving at 8 reuses |
|---|---:|---:|---:|
| Fixed pre-capture Graph | 24/24 | 24/24 | +0.1489 s / lifetime |
| On-demand capture | 14/24 | 11/24 | +0.0077 s / lifetime |

Fixed Graph reaches its measured break-even prefix in all 24 scenarios
(median: 2 trace reuses). The weakest shape family requires five reuses in all
six order/seed cells; all six cells in that family are net-positive at eight
reuses. On-demand capture has a less favorable distribution: only 14/24
scenarios pass the latency/memory proxy, and 11/24 are net-positive at the full
eight-trace horizon. Its capture-triggered request is individually checked,
but this single-worker setup cannot measure how that pause delays other queued
requests.

固定 Graph 在 24 格都于观测前缀内达到回本（中位数 2 条 trace）。最弱 shape family
的 6 格都需要 5 次复用；在 8 次复用时，6 格也全部净盈利。按需捕获的分布更差：只有
14/24 格通过时延/显存代理门禁，且 8-trace 生命周期中 11/24 格净盈利。捕获请求
自身的停顿已单独计入，但单 worker 设计无法测量该停顿对其他排队请求的影响。

## Frozen threshold transfer / 冻结门槛迁移

Using only the six family-0 calibration scenarios, the smallest horizon at
which every fixed-Graph prefix is profitable is two trace reuses. Freeze the
policy `capture iff expected lifetime >= 2` and apply it to the 18 held-out
family-1–3 scenarios:

- At horizon 1, the policy stays eager and misses 9/18 measured profitable
  capture opportunities.
- At horizons 2 and 4, it captures in every held-out scenario, including six
  unprofitable family-3 scenarios.
- At horizon 8, all 18 held-out fixed-Graph candidates are net-positive.

只用 family 0 的 6 个校准场景时，所有 fixed-Graph 前缀都盈利的最小复用期为 2 条
trace。冻结 `expected lifetime >= 2 才捕获` 并应用于 18 个留出场景后：

- 复用期为 1 时保持 eager，但错过 9/18 个实测可盈利机会。
- 复用期为 2 或 4 时，对所有留出场景捕获，其中包含 family 3 的 6 个亏损场景。
- 复用期为 8 时，18 个留出 fixed-Graph 候选均净盈利。

This is evidence that lifetime alone does not transfer as a universal decision
feature across these shape families. It is **not** evidence that an LLM can
diagnose the missing feature: this is a post-hoc deterministic policy audit on
the same measured prefixes, not an independent confirmation or an LLM trial.
The synthetic shapes, small seed count, one GPU, absence of concurrent load,
and GPU-event latency proxy limit the conclusion.

这说明仅用生命周期长度无法在这些 shape family 间形成通用决策规则；它**不能**证明
LLM 能诊断缺失特征。本结果是同一批测量前缀上的事后确定性策略审计，不是独立确认，
也不是 LLM 实验。合成 shape、较少 seed、单卡、无并发负载及 GPU-event 时延代理
均限制了结论范围。

Earlier v2–v4 runs are retained as exploratory artifacts. They are superseded
for policy conclusions because the v2–v3 capture-tail gate did not separately
enforce triggering-request latency. v4 included the capture stall in request
latency but only checked aggregate p99, allowing rare capture stalls to be
diluted; v5 added a separate triggering-request maximum gate. Use v5 only for
the descriptive results above.

此前 v2–v4 原始结果保留为探索性产物。由于 v2–v3 未单独门禁捕获触发请求的尾时延，
v4 又早于最终的捕获请求停顿收据，因此不用于策略结论；以上描述性结果只采用 v5。

## Next experiment / 下一项实验

The next experiment should not add more LLM calls yet. It should turn the
observed heterogeneity into a prospective, independent test:

1. Add new shape families and fresh worker lifetimes; keep family 0 sealed as
   calibration and do not retune on families 1–3.
2. Before any capture trial, estimate an incumbent's per-trace runtime and
   expected reuse horizon from a declared warm-up window. Freeze a
   cost-aware deterministic tuner using only calibration data.
3. Compare eager, the frozen tuner, and a predeclared fixed capture policy at
   horizons 1/2/4/8. Use fresh randomized process order and independent
   confirmation lifetimes; charge all warm-up, capture and measurement time.
4. Only if the new holdout contains both worthwhile and unprofitable actions
   under the same hard gates should the feedback study begin: same-model blind
   versus measurement-visible LLM, plus the cost-aware non-LLM tuner. Keep a
   separate no-probe deployment baseline and score net value, false captures,
   missed profitable opportunities and decision cost.
5. Upgrade to a concurrent serving trace before making claims about queue p99
   or production routing. The current synthetic block gate is only a
   candidate-space and measurement-protocol check.

下一轮暂不增加 LLM 调用，而应把观察到的异质性转成前瞻、独立的检验：

1. 增加新的 shape family 和全新 worker 生命周期；family 0 仅用于校准，不再用
   family 1–3 调规则。
2. 在捕获前用声明好的 warm-up 窗口估计 incumbent 每条 trace 的耗时和预计复用期，
   只用校准集冻结成本感知确定性调优器。
3. 在复用期 1/2/4/8 下比较 eager、冻结调优器和预注册的固定捕获策略。随机化新
   进程顺序，并用独立生命周期确认；warm-up、捕获和测量时间全部计费。
4. 只有新留出集在相同硬门禁下同时存在值得做与不值得做的动作，才启动反馈实验：
   同模型盲反馈/可见测量 LLM，加成本感知非 LLM 调优器；另留无探测部署基线，报告
   净收益、错误捕获、漏掉的盈利机会和决策成本。
5. 在声称队列 p99 或生产路由前，升级为并发 serving trace。当前合成 block 门禁
   只用于检查候选空间和测量协议。

## Validation / 验证

Targeted tests: `python -m pytest -q tests/test_cuda_attention_block_probe_gate.py tests/test_cuda_attention_lifetime_policy.py tests/test_cuda_graph_residency_lifecycle.py tests/test_cuda_action_feedback_trace.py`
