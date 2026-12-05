# CUDA Graph residency lifecycle experiment
# CUDA Graph 驻留生命周期实验

## Result / 结果

This is a **mechanism feasibility gate**, not an LLM study. Flash SDPA was
fixed. A single shape selected from a calibration histogram was captured once
before requests; the graph was then reused for 16 request bursts in each
measured process. The eager and Graph arms ran in separate processes and were
interleaved. Each trace pair had the same shape multiset; only order changed
from clustered to smooth weighted round-robin.

本实验是**机制可行性门禁**，不是 LLM 研究。固定 Flash SDPA；根据校准频数选择
一个 shape，在请求到来前捕获一次，随后在同一进程的 16 个请求 burst 中复用。
eager 与 Graph 使用独立进程并交错运行。每对 trace 的 shape 多重集相同，仅将
请求顺序从聚集改为平滑加权轮转。

| Measure | Observation |
|---|---:|
| Paired cells | 18 (3 trace profiles × 2 orderings × 3 repeats) |
| Correctness preflight | 36/36 passed |
| Graph hard-gate passes | 12/18 |
| Graph profitable among all cells | 0/18 |
| Mean eager-minus-Graph trace wall | −0.239 ms (Graph slower in 18/18 cells) |
| Mean one-time capture cost | 24.24 ms |
| Graph cache allocated-memory delta | 1.00 MiB |
| Mean Graph queue p99, clustered / spread | 18.49 / 19.40 ms |
| Mean projected net across 100 lifecycles | −2.81 s over the 12 gate-passing cells |

The 20 ms p99 and 16 MiB cache-memory limits were preregistered in the runner.
Spread traffic exceeded the latency limit in six cells. All 12 clustered cells
passed those two gates, but Graph still made each burst about 0.15–0.32 ms
slower, before charging the 23–25 ms one-time capture. The projected net is
therefore negative. This is a projection under the declared 100-lifecycle
horizon, not measured long-run profit.

20ms p99 与 16MiB 缓存显存门槛在运行前写入脚本。spread 流量有 6 格超过延迟
门槛。12 格 clustered 流量通过两项硬门禁，但 Graph 每个 burst 仍慢约
0.15–0.32ms，尚未计算 23–25ms 的一次性捕获成本。因此预测净收益为负。该值是
在预设 100 个生命周期下的外推，不是实测长期收益。

## Interpretation / 解释

This workload does not provide a viable Graph action for an LLM to discover:
the fixed candidate is dominated by eager under the measured path and gates.
Running feedback/no-feedback LLM arms now would mainly measure whether the
model resists a bad candidate, not whether feedback helps it choose among
worthwhile orchestration actions. The earlier pilot also captured inline on
request paths and treated each trace as a separate lifecycle; its “net” must
not be used as production-serving evidence.

当前负载没有提供值得 LLM 搜索的 Graph 动作：固定候选在测得路径与门禁下被 eager
支配。此时运行有/无反馈 LLM 对照，主要测到的是模型能否拒绝坏候选，而不是反馈
能否帮助它在有价值的编排动作中作选择。此前先导还在请求路径内捕获，并把每段
trace 当作单独生命周期；其中的“净收益”不可作为生产 serving 证据。

The first-principles consequence is to change the **execution region**, not to
relax the gate or add more LLM calls. A single Flash SDPA call may be too small
for CUDA Graph to repay dispatch/copy overhead. The next mechanism experiment
should capture a representative multi-op attention block (fixed kernel and
semantics), compare eager with Graph over the same request burst, and include
real mutable input-buffer writes in both arms. Only if independent repeats
produce at least one gate-passing, net-profitable action should the three-arm
study begin: deterministic heuristic, equal-budget blind LLM, and
feedback-visible LLM. Their immutable receipt must separate action change,
confirmation, deployment result, and full decision cost.

第一性原理上的下一步是扩大**执行区域**，而不是放宽门禁或增加 LLM 调用。单个
Flash SDPA 调用可能太小，无法抵消 CUDA Graph 的分派/拷贝开销。下一轮机制实验
应固定 kernel 与语义，捕获有代表性的多算子 attention block，在相同 burst 上
比较 eager/Graph，并在两组都计入真实可变输入缓冲区写入。只有独立重复出现至少
一个通过硬门禁且扣费后盈利的动作，才启动三组对照：确定性启发式、等预算盲
LLM、可见反馈 LLM。不可变收据须分别记录动作变化、独立确认、部署结果和完整
决策成本。

## Reproducibility / 复现

- Runner: `scripts/run_cuda_graph_residency_lifecycle.py`
- Tests: `tests/test_cuda_graph_residency_lifecycle.py`
- Raw results: `benchmark_results/cuda-graph-residency-lifecycle-20261204-v2/`
- Protocol and runner digest: `protocol.json`
