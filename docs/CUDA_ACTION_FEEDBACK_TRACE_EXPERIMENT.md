# CUDA Graph action feedback trace experiment
# CUDA Graph 执行编排反馈实验

## Status

Prospective mechanism pilot executed on one RTX 5060 Ti. This is **not**
evidence of feedback-driven search gain: all six held-out feedback/blind pairs
selected the same action, and no decision deployed a newly confirmed action.
The experiment is underpowered (three trace families, one model, one GPU) and
its timing/cost protocol needs refinement before a confirmatory study.

本轮在单张 RTX 5060 Ti 上实跑，属于前瞻机制先导，**不是反馈驱动搜索增益
证据**：6 对留出决策中，有反馈与盲反馈选择完全相同，且没有任何决策部署新确认
的动作。实验样本不足（三个 trace family、一个模型、一张 GPU）；正式确认前还
需改进计时和成本协议。

## First-principles question

An LLM cannot be credited for choosing an orchestration change unless (1) the
change produces a verified execution-path difference, (2) its safety and
deployment costs are measured independently, and (3) feedback changes a
decision that improves an untouched workload after all costs. Therefore the
pilot first fixes Flash SDPA and tests one execution factor: when a single
CUDA Graph may become resident and whether non-resident shapes fall back to
eager. The operator implementation, inputs' shape marginals, SLA, and
candidate menu are held fixed.

只有先验证编排确实改变执行路径、独立测出安全与部署成本、再证明反馈改变的
决定能在未触碰负载上获益，才能把收益归因给 LLM。因此本先导固定 Flash SDPA，
只测试单 Graph 的驻留和 eager 回退；固定算子、shape 边际频数、SLO 与动作菜单。

## Protocol

- Four trace families; each sibling pair has the exact same multiset and request
  count. `clustered` groups equal shapes; `spread` interleaves them.
- One resident Graph slot; it expires after more than two logical request
  slots without a hit. Policies are `eager`, capture after two nearby requests
  (`early`), or capture after eight (`late`).
- One calibration family is separate from three evaluation families. Same
  shape values across calibration and evaluation are intentional: graph-hit
  behavior requires exact shapes. Evaluation inputs use independent seeds.
- Feedback and blind arms share a neutral pre-feedback model call and parent
  decision. Both then receive an equal-token-format prompt; blind gets a
  neutral placeholder, feedback gets the measured early-policy outcome.
- Non-eager proposals require a fresh-process confirmation. The deterministic
  runtime gate requires correctness, p99 queue latency ≤20 ms, extra allocated
  memory ≤16 MiB, and projected savings over 100 lifecycles to exceed all
  charged same-GPU wall time. Rejected proposals retain their costs.
- A separate static eager / static early comparator is descriptive only. It is
  not a policy-learning arm. No candidate is approved from a scoring trace.
- Probe and model-call costs are recorded as raw wall seconds and charged
  1:1 against projected GPU-time savings. This is an accounting proxy, not a
  measured GPU-energy or GPU-occupancy conversion.

Four 个 trace family 的 clustered/spread 兄弟 trace 请求数和 shape 频数完全
相同，只改变请求顺序。单个 Graph 槽位在超过两个逻辑请求间隔未命中后失效。
校准使用 family 0，family 1–3 留出；相同 shape 值是有意设计的精确命中条件，
输入张量使用独立种子。反馈与盲反馈共享中性首轮调用、父状态和动作预算；区别
只在实测结果或中性占位。非 eager 提案需独立进程确认，并通过正确性、p99 ≤20ms、
额外显存 ≤16MiB 及扣除全成本后的 100 次复用回本门禁。

## Observed results

| Measure | Result |
|---|---:|
| Held-out paired decisions | 6 |
| Model decisions with matched prompt token counts | 6/6 |
| Feedback action choices | eager 6/6 |
| Blind action choices | eager 6/6 |
| Paired decisions with different selected action | 0/6 |
| Feedback proposals passing to fresh confirmation | 0/6 |
| Shape execution paths changed by trace order | yes |
| Correctness preflights / evaluation runs | passed for all completed receipts |
| Mean charged net, feedback / blind | −6.312 / −6.336 proxy-seconds per decision |

The grouped trace produced Graph capture/replay, while the spread sibling
produced eager fallback only. This verifies the residency mechanism, not a
deployment benefit. Capture was expensive: for family 1, the first early
clustered trace took about 94.9 ms of service time versus 8.36 ms eager, with
an observed p99 of 21.4 ms; family 3's early clustered p99 was 56.1 ms and
failed the 20 ms gate. The capture event is charged inside the measured trace,
not added again.

All six feedback/blind pairs chose eager, so there is no evidence that seeing
the measurement changed the action. Their net-cost differences are not a
search effect: the chosen action is identical, and remaining differences are
principally the measured local-model wall time. The net figure is conditional
on the declared 1:1 cost proxy; this run did not establish where Ollama placed
model computation or convert its energy/occupancy into GPU-time. Do not
interpret the small positive static-early estimates as wins: there is one
scoring execution per cell, and those tiny differences are within timing noise.

成组 trace 出现 Graph 捕获/重放，交错 trace 仅走 eager 回退，证明驻留状态机确实
改变路径，但不证明部署获益。首次捕获很贵：family 1 的 early 成组 trace 服务
耗时约 94.9ms，eager 约 8.36ms，观察到的 p99 为 21.4ms；family 3 的 early
p99 为 56.1ms，未通过 20ms 门禁。捕获已计入 trace 服务时间，没有重复扣除。

有反馈和盲反馈都选 eager，因此没有证据表明测量改变了动作。两组净成本差异
不能解释为搜索收益：动作相同，剩余差异主要是本地模型调用墙钟时间。净值依赖
预先声明的 1:1 成本代理；本轮没有确认 Ollama 的计算放置，也未把能耗/占用换算
成 GPU 时间。静态
early 的微小正估计来自每格仅一次 scoring 执行，处于计时噪声范围，不应当作胜例。

## Audit limitations and next experiment

This pilot's logical arrival schedule is used to reconstruct queue latency after
each operation; GPU work itself is executed synchronously rather than by a
production asynchronous request scheduler. The synthetic TTL is request-slot
based. Each cell has one timing sample, and only three held-out trace families
exist. The simple cost-aware rule is exploratory, not a validated baseline.
The LLM's declared belief fields were recorded but not independently graded;
the experiment tests action choice, not diagnostic explanation quality.

Next, do not add more model calls to this menu yet. First fix the measurement
design: use repeated, randomized paired runs for each trace/action; replace the
synthetic arrival reconstruction with an actual paced request queue; separate
warm resident replay, capture, eviction, and fallback costs; calibrate the
20 ms SLO on the baseline; and enlarge trace families before selecting a
deployment threshold. Freeze that rule, then rerun paired feedback/blind
decisions on untouched trace families. Report action change, independently
confirmed deployment, net savings, and full same-GPU decision cost separately.

当前逻辑到达时间是在每个同步操作完成后重建队列延迟；GPU 执行并非生产级异步
请求调度器。TTL 也是请求槽位合成规则。每格仅一次计时，留出只有三个 trace
family；非 LLM 成本规则尚未验证。模型的瓶颈/反事实字段有记录但没有独立评分，
所以本实验只测动作选择，不测诊断解释质量。

下一轮不应先增加模型调用。先修实验测量：每条 trace/action 做随机交错的重复配对；
改用真实 paced request queue；分开测常驻重放、捕获、驱逐、回退；在 baseline 上
校准 20ms SLO；扩充 trace family 后再选部署阈值。冻结规则后，在全新 trace
family 上重跑反馈/盲反馈配对，并分别报告动作变化、独立确认部署、净节省和完整
同 GPU 决策成本。

## Artifacts

- Runner: `scripts/run_cuda_action_feedback_trace.py`
- Tests: `tests/test_cuda_action_feedback_trace.py`
- Raw receipts and protocol: `benchmark_results/cuda-action-feedback-trace-20261204-v2/`
