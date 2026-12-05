# Fixed-Flash Graph Action Boundary Experiment
# 固定 Flash 的 Graph 编排边界实验

## Question and decision

Does a CUDA Graph residency action earn its capture cost when the operator is
fixed, and does trace order change the answer when request count and shape
marginals are identical?

The first-principles gate is strict: do not spend model/feedback budget until
the proposed action has a reproducible, correct execution-path change that
meets the predeclared latency and memory constraints. This run did change the
path, but no Graph policy passed that gate. The planned LLM feedback comparison
therefore did not run.

本实验固定 Flash SDPA，只问 Graph 驻留动作能否赚回捕获成本，以及在请求数和
shape 频数相同的情况下，trace 顺序是否改变答案。第一性原理门禁是：在动作尚未
证明能稳定改变路径、保持正确且满足时延/显存约束前，不消耗模型反馈预算。本轮
路径确实改变，但 Graph 策略未通过门禁，因此没有运行 LLM 反馈对照。

## Frozen protocol

- GPU: NVIDIA GeForce RTX 5060 Ti; driver 595.99.02.
- Operator: FP16 causal `torch.nn.functional.scaled_dot_product_attention`,
  forced Flash backend; no backend fallback.
- Four trace families, each with clustered and spread siblings having identical
  shape counts and request arrivals; three randomized action orders per cell.
- Policies: eager, capture after two nearby requests (`early`), and capture
  after eight (`late`); one resident Graph slot, logical TTL of two slots.
- Family 0 is calibration; families 1–3 are held out. The frozen advance rule
  requires one action to win every clustered repeat by at least 2% in at least
  two held-out families, while its spread siblings have no Graph hit.
- Correctness includes the requested input and an alternate input replayed
  through captured buffers. Hard limits: reconstructed p99 proxy ≤20 ms and
  extra allocated memory ≤16 MiB.

固定设备为 RTX 5060 Ti，算子强制使用 FP16 causal Flash SDPA。每个 family 的
clustered/spread 兄弟具有完全相同的 shape 计数和到达间隔；动作执行顺序随机化，
每格三个 seed。family 0 校准，family 1–3 留出。预注册晋级规则要求同一动作在至少
两个留出 family 的全部 clustered 重复中提速至少 2%，同时 spread 兄弟不发生
Graph 命中。数值检查还将另一组输入送入已捕获 buffer，防止只验证静态输入。

## Results

The run completed 72 whole-trace executions and 92,664 request-level timing
observations. All completed receipts passed output checks and path accounting.
The maximum additional allocated memory was 2,855,936 bytes, below the 16 MiB
limit. Clustered traces captured and replayed; spread traces stayed eager.

| Held-out family | Requests / trace | Clustered early / eager service ratio (median of 3) | Early capture contribution (median) | Replay-slot delta vs aligned eager (median) | Clustered early p99 proxy |
|---|---:|---:|---:|---:|---:|
| 1 | 1,536 | 4.334× | 243.983 ms | +4.264 ms | 57.88 ms |
| 2 | 2,048 | 3.548× | 248.556 ms | +5.907 ms | 57.74 ms |
| 3 (low reuse) | 28 | 176.935× | 244.235 ms | +0.168 ms | 223.59 ms |

All three held-out clustered families failed the 20 ms p99 proxy gate and the
2% savings condition. Late capture was likewise not eligible. Spread siblings
had zero Graph replays, as intended by the residency policy. The overall
pre-registered result is `advance=false`.

本轮完成 72 次整 trace 执行、92,664 条请求级计时；所有完整收据均通过数值检查和
路径账本。额外分配显存峰值 2,855,936 字节，低于 16 MiB。成组 trace 触发捕获与
重放，交错 trace 始终 eager。三个留出成组 trace 的 early 策略均未通过 20 ms
p99 代理门禁，且服务总耗时约为 eager 的 3.5–4.3 倍；低复用 family 的比值因
只有 28 个请求而被约 244 ms 的冷捕获成本主导。预注册结论为 `advance=false`。

The aligned slot decomposition is descriptive, not a causal proof that capture
alone explains the loss. In this implementation capture occurs synchronously
on the request path; each replay copies Q/K/V into static buffers and each
request synchronizes before timing completes. For held-out clustered families,
the capture slot contributes about 244–249 ms, while replay slots collectively
add about 4–6 ms relative to same-slot eager. Thus merely moving capture off
the request path would address the largest measured component, but would not
by itself establish a win: replay-path overhead, queueing, memory residency, and
the deployment's amortization window still need measurement.

按相同请求槽位对齐的分解仅作描述，不能证明捕获是唯一因果因素。当前实现把捕获
同步放在请求路径上；每次重放先将 Q/K/V 复制到静态 buffer，并在计时完成前同步。
留出成组 trace 中捕获槽约贡献 244–249 ms，所有重放槽相对同槽 eager 合计又多
约 4–6 ms。把捕获移出请求路径可能消除最大已测成本，但不能据此宣称获益：重放
路径开销、排队、显存驻留和实际部署的摊销窗口仍须重新测量。

## Interpretation and next experiment

This is a mechanism/action-space gate, **not** evidence that LLMs learned from
feedback. The action menu, as implemented, couples capture to an arriving
request. The next discriminating experiment is to add an explicit
prewarm-before-trace transition, charge its full wall/GPU cost to the same
declared reuse horizon, and then measure a separately paced request queue for
resident replay and eager fallback. Keep capture cost in total net value even
if excluded from request p99. Also compare replay with and without input
staging to identify whether buffer copies are worth their complexity.

Only if that fixed-operator menu yields repeatable profitable and unprofitable
cases should the experiment proceed to equal-budget feedback-visible versus
blind LLM decisions, plus a cost-aware non-LLM optimizer. Those comparisons
must use untouched trace families and count all model, probe, confirmation,
transition, and failure costs.

这是动作空间/机制门禁，不是 LLM 从反馈中学习的证据。当前动作菜单把捕获绑定在
到达请求上。下一项有辨别力的实验应加入“trace 开始前预热 Graph”转换，将全部
预热墙钟/GPU 成本计入同一复用期；随后用独立 paced request queue 测稳态重放与
eager 回退。即使捕获不计入请求 p99，也必须计入总净价值。另应对照有无输入 staging，
测出 buffer copy 的代价。只有固定算子下的动作菜单先产生可复现的盈利与亏损条件，
才进入等预算有反馈/盲反馈 LLM 及成本感知非 LLM 优化器对比；并按完整 trace family
留出，同时计入模型、探测、确认、切换和失败成本。

## Scope and artifacts

This is one GPU, synthetic trace families, one operator and a reconstructed
arrival-queue p99 proxy. It is not production-serving latency or a generalized
CUDA Graph conclusion. No plots are used; the interpretation is based on raw
receipts.

- Protocol and source hashes: `benchmark_results/cuda-action-trace-boundary-20261204/protocol.json`
- Per-cell receipts and summary: `benchmark_results/cuda-action-trace-boundary-20261204/`
- Runner: `scripts/run_cuda_action_trace_boundary.py`
- Underlying worker: `scripts/run_cuda_action_feedback_trace.py`
