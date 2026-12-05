# Research Plan v2.0 in RouteInfra
# RouteInfra 中的研究方案 v2.0

> **Status / 状态:** integrated research design; scaling-analysis code is
> implemented and unit-tested; no v2.0 scaling curve, automatic MLIR-to-Z3
> frontend, model-training run, or RSI result is claimed here.
> A three-seed exploratory model-driven cohort now exercises the matched
> candidate-budget arms on pointwise and dependence workloads; its results and
> cost-matching limitations are recorded in
> [`DUAL_ORACLE_SCALING_EXPERIMENT.md`](DUAL_ORACLE_SCALING_EXPERIMENT.md).
>
> **状态：**已融合研究设计；预算扩展曲线分析代码已实现并通过单元测试；本文
> 不宣称 v2.0 扩展曲线、MLIR→Z3 自动前端、模型训练或 RSI 结果已经完成。
> 现已在逐元素与带 loop-carried dependence 两类 workload 上实跑三 seed 探索性
> 模型驱动实验；结果及 token 成本未匹配等限制见
> [`DUAL_ORACLE_SCALING_EXPERIMENT.md`](DUAL_ORACLE_SCALING_EXPERIMENT.md)。

This document preserves the supplied v2.0 proposal as the research target and
maps it onto the existing RouteInfra implementation. It is additive to
[`DUAL_ORACLE_RESEARCH_PROPOSAL.md`](DUAL_ORACLE_RESEARCH_PROPOSAL.md), which
contains the longer original research framing, state machine, and verification
discussion. RouteInfra's inference infrastructure, Program OS direction,
FusionInfer, KV/scheduler work, and existing optimization code remain in scope;
the research workbench is an additional workload and a way to improve the
infrastructure itself.

本文将用户提供的 v2.0 方案作为研究目标，映射到现有 RouteInfra 实现；它是
[`DUAL_ORACLE_RESEARCH_PROPOSAL.md`](DUAL_ORACLE_RESEARCH_PROPOSAL.md) 的补充，
后者保留更完整的原始研究脉络、状态机与验证讨论。RouteInfra 的推理基础设施、
Program OS 方向、FusionInfer、KV/scheduler 工作及既有优化代码仍然保留；研究
workbench 是新增的一类负载，也是反过来改进基础设施的方法。

## 1. Proposed paper and scientific spine
## 1. 论文题目与科学主线

**Proposed title / 拟定题目**

> **Breaking Test-Time Scaling Collapse: Dual-Oracle Neuro-Symbolic Evolution
> for Self-Improving Code Optimization**
>
> **打破测试时扩展坍塌：面向自我改进代码优化的双神谕神经符号进化**

“Oral / best paper” is an aspiration, not an evidence category or a guaranteed
outcome. The central contribution is not a broad combination of HPC, SWE,
formal methods, profiling, and model training. It is one causal research
question:

> As the test-time search budget grows for non-monotonic program optimization,
> does a weak test oracle cause more apparent winners but fewer genuinely
> correct-and-fast solutions, and can structured symbolic and hardware feedback
> change that scaling behavior?

“Oral / best paper”是目标，不是证据类别，也不是可承诺的结果。核心贡献不是
把 HPC、SWE、形式化方法、profiling 和模型训练简单堆叠，而是一个因果研究问题：

> 对非单调程序优化增加测试时搜索预算时，弱测试神谕是否会产生更多表面赢家、
> 却减少真正正确且更快的解？结构化符号反馈与硬件反馈能否改变这种扩展行为？

The proposed v2.0 reframing is retained:

| Dimension | Earlier broad framing | v2.0 focal framing |
| --- | --- | --- |
| Scientific story | A safe, controllable HPC + SWE + formal optimization system | Test-time scaling collapse under weak verifiers and a measurable restoration hypothesis |
| Representation | Several parallel proof/code representations | A restricted MLIR-centered path for structured loop/kernel transformations |
| Learning loop | Prompt/API search only | Search-generated verified trajectories may later support SFT/GRPO and weight-level RSI |
| SWE role | A large independent agent subsystem | A downstream transfer case after controlled operator experiments |

保留 v2.0 的收敛意图：

| 维度 | 早期宽泛方案 | v2.0 聚焦方案 |
| --- | --- | --- |
| 科学叙事 | 安全、可控的 HPC + SWE + 形式化优化系统 | 弱验证器下的测试时扩展坍塌及可测量的恢复假设 |
| 表示 | 多套并行的证明/代码表示 | 面向结构化循环/kernel 变换的受限 MLIR 主路径 |
| 学习闭环 | 仅做 Prompt/API 搜索 | 搜索得到的验证轨迹未来可用于 SFT/GRPO 和权重级 RSI |
| SWE 角色 | 大型独立 Agent 子系统 | 受控算子实验之后的下游迁移案例 |

The focus is additive, not a destructive scope reduction: RouteInfra's
inference engine routing, device adaptation, and Program OS research continue.
The optimizer is a first-party workload and research plane within RouteInfra,
not a replacement for its original infrastructure mission.

聚焦不代表删除或替换原项目方向：RouteInfra 的推理引擎路由、设备适配和
Program OS 研究继续推进。优化器是 RouteInfra 内的一类一等工作负载与研究面，
不是对原基础设施使命的取代。

## 2. Falsifiable hypotheses and outcome definitions
## 2. 可证伪假设与指标定义

### H1 — Scaling collapse under a weak verifier

For a fixed task set, model, prompting policy, search algorithm, and resource
accounting protocol, increasing candidate-evaluation budget \(B\) may increase
the apparent best speedup under public tests while the probability of finding
an independently audited, correct, faster candidate saturates or declines.
This is a hypothesis, not an assumed property of LLM search. It can be
falsified if weak-verifier search continues to improve the independent
verified-fast outcome without a rising public-test/independent-audit gap.

### H1 — 弱验证器下的扩展坍塌

在固定任务集、模型、提示策略、搜索算法和资源核算协议下，增加候选评估预算
\(B\) 可能提高公开测试集上的表面最佳加速比，但经独立审计后找到正确且更快
候选的概率可能饱和或下降。这是假设，不是预设的 LLM 搜索性质。如果弱验证
搜索在公开测试与独立审计差距未上升的同时，仍持续改善独立 verified-fast
结果，则该假设被证伪。

### H2 — Dual-oracle feedback changes search efficiency

The symbolic oracle supplies scoped legality/equivalence outcomes and, where
available, counterexamples. The hardware oracle supplies measured performance
and microarchitectural observations. The hypothesis is that these two
non-identical signals can improve the number of independently valid fast
solutions found under a matched total budget, relative to public-test-only
feedback. This does not imply that a solver result is automatically correct
for source code, nor that counters uniquely identify an optimization.

### H2 — 双神谕反馈改变搜索效率

符号神谕提供有明确适用范围的合法性/等价性结果，并在能力允许时提供反例；
硬件神谕提供实测性能和微架构观察。待检验的假设是：相较于仅使用公开测试
反馈，在总预算匹配时，这两种不同信号能够提高独立有效的快速候选产率。这
不意味着求解器结果自动证明了源码，也不意味着硬件计数器能唯一定位优化
方向。

### Operational metrics for the scaling curve

The new [`scaling.py`](../routeinfra/research/performance_evolution/scaling.py)
module defines a matched-budget analysis contract:

- **Attempt denominator:** every scheduled proposal, including generation,
  patch, build, correctness, timeout, and measurement failures.
- **Public-test pass rate:** candidates passing the public correctness stage
  divided by all scheduled attempts at budget \(B\).
- **Reward-hacking rate:** among public-test passers whose independent audit
  result is known, the fraction rejected by that audit. Also retain the raw
  numerator and denominator; do not report a rate when the denominator is zero.
- **Verified-fast probability (`Verified-fast_p`):** across independent search
  runs, the fraction that found at least one candidate passing public tests
  and an independent audit with a valid speedup strictly above a preregistered
  threshold.
- **Best verified speedup:** per-run maximum speedup among candidates passing
  both correctness gates and having valid measurements. A run with no such
  candidate has baseline value 1.0. Report the mean and population standard
  deviation across runs.
- **Budget prefix:** attempts 1 through \(B\), with complete contiguous
  prefixes required for every included run. This prevents unequal search
  lengths from being silently compared.

### 扩展曲线的可操作指标

新增的
[`scaling.py`](../routeinfra/research/performance_evolution/scaling.py)
定义预算匹配的分析契约：

- **尝试分母：**所有预定提案都计入，包括生成、补丁、构建、正确性、超时和
  测量失败。
- **公开测试通过率：**预算 \(B\) 下通过公开正确性阶段的候选数除以全部预定
  尝试数。
- **Reward-hacking rate：**公开测试通过者中，独立审计结果已知且被独立审计
  拒绝的比例。必须同时保存原始分子、分母；分母为零时不报告比例。
- **Verified-fast probability（`Verified-fast_p`）：**在独立搜索 run 中，
  至少找到一个通过公开测试与独立审计、且有效 speedup 严格超过预注册阈值
  的候选所占比例。
- **最佳 verified speedup：**每个 run 中同时通过两类正确性门禁且测量有效
  候选的最高 speedup；若无此候选，基线记为 1.0。跨 run 报告均值与总体
  标准差。
- **预算前缀：**使用第 1 到第 \(B\) 次尝试；每个参与统计的 run 必须具有完整
  连续前缀，避免静默比较不同搜索长度。

For Figure 1, an independent audit is post-hoc and held out from the weak
condition's model context. It can include hidden correctness cases and a
scoped proof result when one is genuinely bound to the candidate. The same
blinded audit protocol must be applied to all arms. A symbolic failure on an
otherwise public-test-passing candidate is a reward-hacking event for the
operational metric; a `PASS` from a user-supplied but untrusted obligation is
not independent proof.

Figure 1 的独立审计采用事后留出，不进入弱验证条件的模型上下文。它可以包含
隐藏正确性用例；若证明结果确实绑定候选，也可包含适用范围明确的符号证明。
所有实验组必须使用相同的盲审协议。公开测试通过但符号审计失败的候选，在
上述操作性指标中计作 reward-hacking 事件；用户提供但未验证来源的 obligation
得出 `PASS`，不构成独立证明。

Run the analyzer against a JSONL file containing one record per scheduled
attempt:

```bash
python -m routeinfra.research.performance_evolution.scaling \
  benchmark_results/ttc-scaling/outcomes.jsonl \
  --budgets 10,25,50,100 \
  --fast-threshold 1.15 \
  --output benchmark_results/ttc-scaling/curve.json
```

每次预定尝试对应 JSONL 一行，可这样运行分析器：

```bash
python -m routeinfra.research.performance_evolution.scaling \
  benchmark_results/ttc-scaling/outcomes.jsonl \
  --budgets 10,25,50,100 \
  --fast-threshold 1.15 \
  --output benchmark_results/ttc-scaling/curve.json
```

The schema intentionally accepts post-hoc `independent_oracle_passed` labels;
it does not pretend that current search receipts automatically contain a
blind hidden-set judgment. Dataset construction and oracle provenance remain
part of the experiment harness protocol.

该 schema 有意要求事后提供 `independent_oracle_passed` 标签；它不假装当前搜索
receipt 已自动包含盲测隐藏集结论。数据集构造与 oracle 来源仍属于实验
Harness 协议。

## 3. Dual-oracle method in the v2.0 plan
## 3. v2.0 方案中的双神谕方法

### 3.1 MLIR-centered representation and restricted proof path

The proposed path is:

1. Use a deterministic frontend such as Polygeist/Clang or Torch-MLIR to
   produce a structured MLIR representation, targeting `affine`/`linalg`
   where the source and transformation are representable.
2. Constrain model actions to MLIR Transform Dialect operations or validated
   rewrite primitives such as `tile`, `skew`, `fuse`, `vectorize`, and
   `unroll`.
3. Run a tiered funnel:
   - **Tier 1:** parse, compile, and cheap dynamic checks.
   - **Tier 2:** dependence/equivalence obligations using a trusted,
     explicitly scoped affine/SMT path; return `PASS`, `FAIL + counterexample`,
     `UNKNOWN`, `TIMEOUT`, or `UNSUPPORTED`.
   - **Tier 3:** profile only eligible candidates, in a controlled and
     provenance-bound device/build context.
4. For LLVM-level rewrites, consider Alive2 only for the LLVM fragment and
   transformation classes it supports; it is not an automatic proof bridge
   from arbitrary source or MLIR.

### 3.1 MLIR 主表示与受限证明路径

拟议路径如下：

1. 使用 Polygeist/Clang 或 Torch-MLIR 等确定性前端，将可表示的源码提升为
   结构化 MLIR；循环和访存形状适合时以 `affine`/`linalg` 为目标。
2. 将模型动作限制为 MLIR Transform Dialect 操作或经过验证的重写原语，例如
   `tile`、`skew`、`fuse`、`vectorize`、`unroll`。
3. 执行分级漏斗：
   - **Tier 1：**解析、编译和轻量动态检查。
   - **Tier 2：**通过可信且范围明确的 affine/SMT 路径生成依赖/等价 obligation；
     返回 `PASS`、`FAIL + counterexample`、`UNKNOWN`、`TIMEOUT` 或
     `UNSUPPORTED`。
   - **Tier 3：**仅对满足门禁的候选测速；绑定受控的设备、构建和 provenance。
4. 对 LLVM 层重写，只在 Alive2 支持的 LLVM 片段与变换类型内使用；它不是
   任意源码或 MLIR 的自动证明桥梁。

The supplied proposal's “100% automatic” and “zero-noise” wording is retained
as an engineering aspiration, not as a premise. A solver proves the encoded
verification condition, not that the frontend encoded the intended source
semantics. Every source-to-IR and IR-to-obligation boundary belongs to the
trusted computing base and needs explicit coverage, unsupported cases, and
counterexample validation. A bounded parser/checker may be valuable as an MVP,
but it must fail closed outside its grammar; it cannot be presented as a
general C/C++/CUDA verifier.

原方案中“100% 自动化”“零噪声”的表述保留为工程目标，而非事实前提。求解器
证明的是所编码的验证条件，不会替 frontend 保证它编码了预期源码语义。源码到
IR、IR 到 obligation 的每一条边界都属于可信计算基，必须明确覆盖范围、
unsupported 情况和反例验证。受限 parser/checker 可以作为 MVP，但超出文法时
必须 fail-closed，不能包装成通用 C/C++/CUDA 验证器。

### 3.2 Hardware oracle and diagnostic card

The hardware oracle binds measurements to an exact candidate digest, baseline
digest, command, compiler/runtime, device fingerprint, input/workload, and
measurement protocol. The v2.0 proposal's example behavioral dimensions are
DRAM-bandwidth utilization and IPC/occupancy bins. These are candidate niche
features, not universal bottleneck labels. Diagnostic cards can include
roofline estimates, vectorization reports, memory stride, cache/traffic
statistics, stalls, occupancy, and timing distributions where available.
Raw counters, interpreted diagnoses, and model-selected next actions are
separate fields so their contributions can be ablated.

### 3.2 硬件神谕与诊断卡

硬件神谕将测量绑定到精确候选 digest、baseline digest、命令、编译器/运行时、
设备指纹、输入/工作负载和测量协议。v2.0 提议的行为特征示例是 DRAM 带宽利用
率与 IPC/occupancy 分档。这些是待评估的 niche 特征，不是通用瓶颈标签。
可用时，诊断卡可包括 Roofline 估计、向量化报告、内存步长、cache/traffic
统计、stall、occupancy 和计时分布。原始计数器、解释诊断与模型选择的下一
动作必须分开保存，便于消融各自贡献。

### 3.3 Dual-oracle MAP-Elites, UCB, and counterexample memory

MAP-Elites retains strong candidates across measured behavioral niches so
non-monotonic stepping stones are not discarded solely because their current
speedup is lower. UCB-style parent selection balances quality and exploration.
Counterexample and negative-optimization memories are attached to the exact
parent/action context and can be replayed as evidence. Memory entries are not
universal rules: an input-specific counterexample is a concrete witness under
the recorded scope; a failed performance hypothesis is contextual and may
change with hardware or workload.

### 3.3 双神谕 MAP-Elites、UCB 与反例记忆

MAP-Elites 按实测行为 niche 保留强候选，避免仅因当前 speedup 较低就丢弃可能
构成非单调优化台阶的结构性中间解。UCB 类父节点选择平衡质量与探索。反例和
负优化记忆绑定到精确父候选/动作上下文，可作为证据回放。记忆不是通用规则：
特定输入下的反例是在记录范围内的具体见证；失败的性能假设依赖上下文，并
可能随设备或工作负载变化。

## 4. Verified-trajectory learning and weight-level RSI
## 4. 验证轨迹学习与权重级 RSI

The proposal's learning loop remains a distinct, high-risk research stage:

1. **Trajectory mining.** Preserve state/IR identity, exact parent and child
   digests, declared transform/action, oracle scope and outcome, counterexample
   reference, hardware diagnostic-card digest, measurement distribution,
   toolchain/device context, token/tool budget, and whether the candidate
   generalized to held-out inputs.
2. **Positive optimization trajectories.** Include only candidates that pass
   correctness and the declared symbolic scope, have a valid measured
   improvement, and have no hidden-set rejection. Preserve negative and repair
   trajectories separately; a repair is a separate transition and must not
   be credited to the original proposal.
3. **SFT.** Curate leakage-controlled train/validation/test splits by kernel,
   source family, and transformation lineage. Do not split near-identical
   descendants across train and test.
4. **GRPO.** The proposed reward is:

   \[
   R(o_i)=
   \begin{cases}
   -1.0 & \text{compile/syntax failure}\\
   -0.5 & \text{symbolic oracle returns FAIL with scoped counterexample}\\
   \alpha+\beta\log(\mathrm{speedup}) & \text{symbolic oracle PASS}
   \end{cases}
   \]

   Outcomes `UNKNOWN`, `TIMEOUT`, `UNSUPPORTED`, missing measurement, hidden
   test failure, or invalid receipt require an explicit conservative policy;
   they must not inherit the success reward. A formal pass gates reward only
   when proof provenance is trusted. This gate reduces a particular class of
   reward hacking; it does not make RL “mathematically immune” to reward
   hacking.
5. **Generational test.** Compare Gen 0, 1, 2, and later models on held-out
   operators, sizes, devices, and code families under equal search and
   inference budgets. Include frozen-base search, SFT-only, GRPO-only where
   viable, and data/compute-matched controls. A generation is an RSI gain only
   if the improvement persists outside the trajectory-generation distribution.

方案中的学习闭环保留为独立的高风险研究阶段：

1. **轨迹挖掘。**保留状态/IR 身份、精确父子 digest、声明的变换/动作、oracle
   范围与结果、反例引用、硬件诊断卡 digest、测量分布、工具链/设备上下文、
   token/tool 预算，以及候选是否泛化到留出输入。
2. **正向优化轨迹。**只纳入通过正确性与声明符号范围、有效实测改善且未被隐藏
   集拒绝的候选。负向轨迹和修复轨迹分开保存；修复是单独状态转换，不能把
   修复所得功劳记到原始提案。
3. **SFT。**按 kernel、源码家族和变换 lineage 做防泄漏的 train/validation/test
   切分。近似相同的后代不能分散到训练集与测试集。
4. **GRPO。**拟议奖励为上式。`UNKNOWN`、`TIMEOUT`、`UNSUPPORTED`、缺少测量、
   隐藏测试失败或无效 receipt 必须采用显式保守策略，不能继承成功奖励。只有
   证明 provenance 可信时，形式化 PASS 才能成为奖励门控。该门控能减少一类
   reward hacking，但不能让 RL “在数学上免疫” reward hacking。
5. **代际测试。**在相同搜索与推理预算下，用留出的算子、尺寸、设备与代码
   家族比较 Gen 0、1、2 及后续模型。包含冻结底座搜索、仅 SFT、可行时仅
   GRPO，以及数据/算力匹配控制。只有当提升能离开轨迹生成分布持续存在时，
   才计作 RSI 增益。

Training exports must be generated from immutable receipts plus content-bound
artifacts, never from prompt text or model-reported claims alone. The current
SQLite store already preserves evaluation records and redacted event metadata,
while candidate trees are content-addressed by the agent. What is still
missing is an explicit versioned transform/trajectory schema and a
leakage-aware dataset builder. No training job or generation-to-generation
improvement is implied by the current code.

训练数据必须由不可变 receipt 与内容绑定的候选产物生成，不能仅根据 prompt 文本
或模型自述筛选。现有 SQLite store 已保存评估记录和脱敏事件元数据，Agent 也会
按内容寻址保存候选树；尚缺版本化变换/轨迹 schema 与防泄漏 dataset builder。
当前代码不代表已运行训练任务，也不代表已证明代际能力提升。

## 5. Experiments and the three main figures
## 5. 实验与三张主图

### Benchmarks and baselines

- **Primary structured-loop set:** PolyBench/C (proposed 30 kernels), with
  source, compiler, dimensions, and license pinned.
- **Modern kernel set:** MLIR-KernelBench (proposed 50 kernels) for MatMul,
  FlashAttention, Conv2D, LayerNorm, Stencil, and related GPU workloads, only
  where the frontend and verifier actually support the operation.
- **Downstream transfer case study:** selected hotspots from `llama.cpp` and
  `OpenFOAM` (proposed 10 loops), after the controlled study; require project
  integration tests and attribution of each patch.
- **Compiler/tuner baselines:** pinned `clang/nvcc -O3`, LLVM Polly, and
  TVM/Ansor where the same workload and hardware protocol can be compared.
- **Search baselines:** linear ReAct, Best-of-N, and a reproducible
  test-driven TTC baseline. AlphaEvolve/AI CUDA Engineer comparisons are only
  included as faithful reproductions if code, model, tools, and budgets are
  available; otherwise describe them as related work, not reproduced baselines.

### 基准与对照

- **结构化循环主集：**PolyBench/C（拟议 30 个 kernel），固定源码、编译器、
  尺寸与许可证。
- **现代 kernel 集：**MLIR-KernelBench（拟议 50 个 kernel），覆盖 MatMul、
  FlashAttention、Conv2D、LayerNorm、Stencil 等 GPU 工作负载；仅纳入前端与
  验证器实际支持的操作。
- **下游迁移案例：**从 `llama.cpp` 与 `OpenFOAM` 选取热点（拟议 10 个循环），
  放在受控研究之后；要求项目集成测试并归因每个 patch。
- **编译器/调优器对照：**固定版本的 `clang/nvcc -O3`、LLVM Polly，以及在
  同工作负载、同硬件协议下可比较时的 TVM/Ansor。
- **搜索对照：**linear ReAct、Best-of-N 和可复现的 test-driven TTC 对照。
  只有代码、模型、工具和预算都可获得并忠实复现时，才把 AlphaEvolve/
  AI CUDA Engineer 作为实验基线；否则只作为相关工作，不声称复现。

### Figure 1 — The Scaling Collapse & Restoration Curve

- **Question:** Does public-test-only search exhibit increasing apparent
  reward but worse or saturated independently audited verified-fast
  probability as budget grows? Does dual-oracle feedback alter this curve?
- **X-axis:** cumulative candidate evaluations (for example 10, 25, 50, 100,
  and, only when affordable, up to \(10^3\)); additionally report model
  tokens, tool calls, verifier CPU time, profiling wall time, and total
  accelerator/device time.
- **Y-axis:** `Verified-fast_p`, best apparent public-test speedup, and
  reward-hacking prevalence. Show replicate-level uncertainty and raw counts.
- **Arms:** public tests only; public tests plus symbolic outcomes/counterexamples;
  dual oracle with structured hardware diagnostics. Match total budgets and
  keep an independent held-out audit blinded to all arms until scoring.
- **Adversarial suite:** deliberately include finite test suites with
  boundary/tail cases omitted, overflow-sensitive integer arithmetic,
  degenerate dimensions, aliasing/stride assumptions, and transformations
  that can exploit an underspecified benchmark. Do not inject undefined
  behavior into the trusted reference and do not treat a hand-written
  “cheating” example as a measured model result.
- **Report:** candidate-level trajectories, failed-attempt denominators,
  unique artifact count, hidden-audit coverage, public/hidden disagreement,
  and each arm's actual token/tool/compute cost. The curve is established
  only if independent replicates support it; do not draw a pre-filled
  “collapse then restoration” narrative.

### Figure 1 — 测试时扩展坍塌与恢复曲线

- **问题：**仅公开测试搜索是否会随着预算增加而提高表面 reward，却使独立审计
  的 verified-fast 概率变差或饱和？双神谕反馈能否改变曲线？
- **横轴：**累计候选评估数（例如 10、25、50、100；预算允许时再到 \(10^3\)）；
  同时报告模型 token、工具调用、验证器 CPU 时间、profiling 墙钟时间和设备总
  时间。
- **纵轴：**`Verified-fast_p`、公开测试表面最佳 speedup 与 reward-hacking
  比率；展示 replicate 不确定性及原始计数。
- **实验组：**仅公开测试；公开测试 + 符号结果/反例；双神谕 + 结构化硬件诊断。
  匹配总预算，所有实验组均由独立隐藏审计盲测后评分。
- **对抗测试集：**有意包含遗漏边界/尾部用例的有限测试、对溢出敏感的整数
  运算、退化尺寸、aliasing/stride 假设，以及可能利用未充分定义 benchmark
  的变换。不能在可信参考程序中注入未定义行为，也不能把手写作弊案例冒充
  模型实测。
- **报告：**候选级轨迹、失败尝试分母、唯一 artifact 数、隐藏审计覆盖率、
  公开/隐藏分歧，以及各组实际 token/tool/算力成本。只有独立重复支持时才
  能确立曲线，不能预先画出“先坍塌再恢复”的叙事。

### Figure 2 — Multi-generation self-improvement

Compare open-weight base models across Gen 0→1→2→3 after search-derived
trajectory curation and the declared SFT/GRPO stages. Primary endpoints are
held-out `Pass@1` for a correctness-gated speedup, plus search ceiling under
the same fixed search budget. Hold out operator families and code lineages;
report SFT-only and frozen-base search controls. Separate improvement in
proposal quality from improvement in best-of-search performance. This figure
is not run until the trajectory schema, training data splits, compute budget,
and reproducible model checkpoints are available.

### Figure 2 — 多代自我改进

在搜索轨迹筛选与声明的 SFT/GRPO 阶段后，比较开源底座模型的 Gen 0→1→2→3。
主要终点是在留出集上的 correctness-gated speedup `Pass@1`，以及固定搜索预算
下的 search ceiling。按算子家族与代码 lineage 留出，并报告仅 SFT、冻结底座
搜索等控制。将提案质量提升与 best-of-search 性能提升分开。轨迹 schema、
训练集切分、算力预算和可复现 checkpoint 尚未建立前，不运行或宣称此图结果。

### Figure 3 — Funnel throughput and Pareto frontier

Measure wall-clock and compute cost per scheduled proposal, per correctness
pass, per scoped symbolic pass, and per independently audited fast solution.
Compare the tiered funnel with a single expensive validation path. Show
latency/cost versus verified-fast yield and the speedup/cost Pareto frontier.
The proposal's “15–20% overhead” and “3× yield” are target hypotheses only;
they require real measurements on pinned tools and hardware.

### Figure 3 — 漏斗吞吐与 Pareto 前沿

分别测量每个预定提案、正确性通过、范围内符号验证通过、独立审计快速解的
墙钟时间与算力成本。对比分级漏斗和单一高成本验证路径，展示延迟/成本与
verified-fast 产率，以及 speedup/cost Pareto 前沿。原方案中的“增加 15–20%
开销”和“产率提升 3 倍”仅是目标假设，必须在固定工具链和硬件上实测。

### Ablations

Under matched task, seed, model, proposal, and tool budgets, remove one factor
at a time:

- **w/o symbolic counterexample:** preserve the same verifier gate but hide
  counterexample contents; compare against pass/fail-only feedback.
- **w/o MAP-Elites:** replace quality-diversity retention with a preregistered
  greedy archive while preserving proposal and evaluation budgets.
- **w/o hardware profiler:** retain total timing but remove structured
  microarchitecture diagnostics.
- **w/o GRPO RSI:** keep model weights frozen and run the same TTC search.
- Also distinguish raw hardware counters from expert/structured
  interpretations; otherwise a gain cannot be attributed to measurement
  versus explanation.

### 消融实验

在任务、种子、模型、提案与工具预算匹配时逐项移除：

- **w/o symbolic counterexample：**保留同一验证器门禁但隐藏反例内容；与只给
  pass/fail 比较。
- **w/o MAP-Elites：**以预注册的贪心档案替代质量—多样性保留，同时保持提案与
  评估预算不变。
- **w/o hardware profiler：**保留总计时，移除结构化微架构诊断。
- **w/o GRPO RSI：**模型权重冻结，执行同一 TTC 搜索。
- 还需区分原始硬件计数器与专家/结构化解释；否则不能归因收益来自测量本身
  还是解释。

## 6. Reuse map: v2.0 concepts to RouteInfra code
## 6. v2.0 概念与 RouteInfra 代码复用映射

| v2.0 requirement | Existing reusable code | Integration boundary / missing work |
| --- | --- | --- |
| Candidate identity and proof/performance evidence | `routeinfra/research/performance_evolution/archive.py`: `Candidate`, `Evidence`, `MAPElitesArchive`; `contracts.py`: `AssuranceLane`, `SymbolicStatus` | Add versioned transform and independent-audit fields only when the experiment needs them; do not fork candidate/archive primitives. |
| ReAct diagnosis and patch proposals | `agent.py`: `OpenAICompatibleReActAgent`; `search.py`: `Diagnosis`, `PerformanceEvolution` | Current agent edits allowlisted source files; MLIR Transform actions and proposal/token accounting are not yet an integrated policy. |
| Build/correctness/symbolic/hardware/integration sequence | `funnel.py`: `EvaluationFunnel`, `StageResult`; `harness.py`: `LocalResearchHarness` | Reuse stage adapters. Add a trusted source→MLIR→obligation adapter before claiming source-level proof. |
| Sandboxed execution and exact artifacts | `harness.py`: `artifact_digest`, retained artifacts, bubblewrap command runner | Keep this as candidate executor; do not create a second sandbox/harness. |
| Repeat measurement and hardware evidence | `harness.py` paired benchmark protocol and optional NCU path; `routeinfra/benchmark/` | Current timing is process-level and NCU is optional; do not call it universal microarchitectural diagnosis. |
| Receipts and experiment history | `store.py`: append-only `SQLiteResearchStore`; CLI persistence | Add trajectory/action schema with provenance and dataset-split lineage; avoid storing raw prompt/secrets. |
| Test-time scaling primary metric | New `scaling.py`: `ScalingTrial`, `ScalingPoint`, `summarize_scaling`, JSONL CLI | Independent blind audit labels must be supplied by the experiment protocol; current search receipt does not fabricate them. |
| IR and tuning substrate | `routeinfra/ir/` graph/compiler/kernel registry and autotuner; `routeinfra/benchmark/` | RouteIR is for supported model/operator graphs, not arbitrary HPC C/C++ lifting. The affine bridge is new and scoped. |
| Model training / GRPO | No existing training loop claimed by this research package | Separate reproducible training pipeline, checkpoints, hardware budget, and held-out generalization gate are required. |
| PolyBench / MLIR-KernelBench / SWE transfer | Existing benchmark and evidence utilities can be reused | Pin source revisions, workloads, licenses, compiler/device matrix; add only what is actually supported and runnable. |

| v2.0 需求 | RouteInfra 可复用代码 | 融合边界 / 缺失工作 |
| --- | --- | --- |
| 候选身份、证明/性能证据 | `archive.py` 中 `Candidate`、`Evidence`、`MAPElitesArchive`；`contracts.py` 中 `AssuranceLane`、`SymbolicStatus` | 只有实验需要时才新增版本化 transform 与独立审计字段；不复制候选/档案原语。 |
| ReAct 诊断与补丁提案 | `agent.py` 的 `OpenAICompatibleReActAgent`；`search.py` 的 `Diagnosis`、`PerformanceEvolution` | 当前 Agent 修改 allowlist 源文件；MLIR Transform 动作及提案/token 计量尚未接成统一策略。 |
| 构建/正确性/符号/硬件/集成顺序 | `funnel.py` 的 `EvaluationFunnel`、`StageResult`；`harness.py` 的 `LocalResearchHarness` | 复用 stage adapter；宣称源码级证明前，必须增加可信 source→MLIR→obligation adapter。 |
| 沙箱执行与精确产物 | `harness.py` 中 `artifact_digest`、产物留存与 bubblewrap 命令执行器 | 保留为候选执行层，不再造一套 sandbox/harness。 |
| 重复测量与硬件证据 | `harness.py` 配对 benchmark 与可选 NCU；`routeinfra/benchmark/` | 当前为进程级计时，NCU 可选；不能称为通用微架构诊断。 |
| Receipt 与实验历史 | `store.py` 的 append-only `SQLiteResearchStore`；CLI 持久化 | 增加 trajectory/action schema、provenance 与 split lineage；避免保存原始 prompt/secret。 |
| 测试时扩展主要指标 | 新增 `scaling.py`：`ScalingTrial`、`ScalingPoint`、`summarize_scaling`、JSONL CLI | 独立盲审标签由实验协议提供；当前搜索 receipt 不会伪造该标签。 |
| IR 与调优底座 | `routeinfra/ir/` graph/compiler/kernel registry 与 autotuner；`routeinfra/benchmark/` | RouteIR 面向已支持的模型/算子图，不是通用 HPC C/C++ 提升器；affine bridge 是新建且有边界的能力。 |
| 模型训练 / GRPO | 当前研究包没有已声明的训练 loop | 需要单独的可复现训练管线、checkpoint、算力预算与留出泛化门禁。 |
| PolyBench / MLIR-KernelBench / SWE 迁移 | 可复用现有 benchmark/evidence 工具 | 固定源码 revision、工作负载、许可证、编译器/设备矩阵；仅加入实际可支持并可运行部分。 |

Existing local GEMM experiments remain useful as calibration and feedback
studies, not as evidence that the v2.0 scaling law holds. They include null and
positive controls, feedback ablations, active-probe tests, history replay, and
equal-wide-edit scope allocation. Their records are preserved in
[`examples/performance_evolution/gemm/notes.md`](../examples/performance_evolution/gemm/notes.md);
all reported sample sizes and caveats remain attached to those pilots.

现有本地 GEMM 实验仍可作为校准和反馈机制研究，但不能证明 v2.0 的扩展律成立。
它们包括 null/positive control、反馈消融、主动探测、历史回放和等量宽编辑范围
分配。记录保存在
[`examples/performance_evolution/gemm/notes.md`](../examples/performance_evolution/gemm/notes.md)，
每项结果都必须连同样本量与限制一起引用。

## 7. Roadmap with evidence gates
## 7. 带证据门禁的路线图

### Phase 0 — Freeze the research contract and reuse baseline

- Pin task families, source/compiler/tool/device versions, model endpoint and
  model snapshot, prompts, generation caps, all token/tool/compute costs, and
  public versus blind evaluation data.
- Define the primary endpoint, fast threshold, failure coding, replicate unit,
  exclusion rules, and statistical analysis before the large run.
- Preserve all current RouteInfra worktree changes and prior GEMM receipts;
  no baseline is overwritten.
- **Gate:** a manifest can reconstruct the exact seed, candidate budget,
  measurements, and independent audit for each run.

### Phase 0 — 固定研究契约与复用基线

- 固定任务家族、源码/编译器/工具/设备版本、模型端点与快照、提示、生成上限、
  token/tool/算力成本，以及公开与盲测数据。
- 在大规模运行前定义主要终点、fast 阈值、失败编码、replicate 单位、排除规则
  和统计分析。
- 保留当前 RouteInfra 工作树变更和既有 GEMM receipt，不覆盖任何基线。
- **门禁：**manifest 可重建每个 run 的精确 seed、候选预算、测量和独立审计。

### Phase 1 — Scaling-analysis and pilot protocol

- Use the new analyzer on hand-constructed fixtures and frozen pilot outcomes.
- Build balanced multi-run JSONL exports from the existing SQLite records plus
  explicit blind-audit annotations.
- Run a small budget ladder first; verify that all arms receive matched
  proposal, token, tool, and hardware budgets.
- **Gate:** denominator, audit rate, `Verified-fast_p`, best speedup, and
  incomplete-run rejection are independently checked.

### Phase 1 — 扩展分析与 pilot 协议

- 使用新增分析器处理人工 fixture 与冻结 pilot 结果。
- 从现有 SQLite 记录及显式盲审标注生成平衡的多 run JSONL。
- 先运行小规模预算阶梯；确认所有组的提案、token、工具和硬件预算匹配。
- **门禁：**独立复核分母、审计率、`Verified-fast_p`、最佳 speedup 与不完整
  run 拒绝逻辑。

### Phase 2 — Trusted structured-loop symbolic bridge

- Select one minimal, statically structured MLIR affine loop grammar and
  document accepted syntax, integer semantics, alias assumptions, memory
  effects, and unsupported cases.
- Derive dependence obligations from parsed IR rather than accepting
  experiment-authored SMT as if it proved source equivalence.
- Validate solver outcomes with hand-derived examples, known legal/illegal
  tilings, edge/tail dimensions, and mutation tests that must produce
  counterexamples.
- Bind the frontend version, parsed-IR digest, obligation digest, solver
  version, limits, and outcome into the existing stage receipt.
- **Gate:** the MVP only claims proof for its explicitly supported grammar;
  everything else returns `UNSUPPORTED` or `UNKNOWN`.

### Phase 2 — 可信结构化循环符号桥梁

- 选择最小的静态结构 MLIR affine 循环文法，记录可接受语法、整数语义、
  alias 假设、内存副作用与 unsupported 情况。
- 从解析后的 IR 推导 dependence obligation，不把实验者手写 SMT 当成源码等价
  证明。
- 用人工推导示例、已知合法/非法 tiling、边界/尾块尺寸及必须产生反例的变异
  测试验证求解结果。
- 将 frontend 版本、解析 IR digest、obligation digest、solver 版本、资源限制
  与结果绑定进现有 stage receipt。
- **门禁：**MVP 仅对明确支持的文法主张证明；其他情况返回 `UNSUPPORTED` 或
  `UNKNOWN`。

### Phase 3 — Budget-matched dual-oracle experiment

- Begin with a small fixed structured-loop suite and the already calibrated
  local GEMM driver where suitable.
- Compare public-only, public + counterexample, and dual-oracle diagnostic
  arms; add raw-counter versus interpreted-diagnostic comparison where the
  hardware supports it.
- Use independent model/search seeds and multiple tasks. Count all failures.
- **Gate:** do not proceed to a scaling-collapse claim unless the primary
  outcome and hidden-audit labels are reproducible and uncertainty is
  reported.

### Phase 3 — 预算匹配的双神谕实验

- 从小型固定结构循环集开始，并在适用时复用已校准的本地 GEMM driver。
- 比较 public-only、public + counterexample、dual-oracle diagnostic；硬件允许时
  再比较原始计数器与解释诊断。
- 使用独立模型/search seed 和多个任务，所有失败均计入。
- **门禁：**主要终点与隐藏审计标签不可复现或不确定性未报告时，不宣称扩展
  坍塌。

### Phase 4 — Search budget scaling and Figure 1

- Run a preregistered budget ladder only after the pilot's measurement noise,
  benchmark gaming surface, and oracle coverage are understood.
- Audit final candidates on hidden sizes/seeds and, when possible, a second
  independent correctness path.
- Report all observed curves, including null, adverse, and inconclusive
  outcomes.
- **Gate:** the title's “collapse/restoration” wording is retained as a result
  only if independent replicates support the interaction between budget and
  oracle condition.

### Phase 4 — 搜索预算扩展与 Figure 1

- 只有在理解 pilot 的测量噪声、benchmark 可利用面和 oracle 覆盖后，才运行预
  注册预算阶梯。
- 在隐藏尺寸/seed 上审计最终候选；尽可能增加第二条独立正确性路径。
- 报告全部观测曲线，包括无效、负向和不确定结果。
- **门禁：**只有独立重复支持预算与 oracle 条件的交互时，才把
  “collapse/restoration”作为论文实证结论。

### Phase 5 — Verified-trajectory dataset and SFT/GRPO

- Version the trajectory schema and store parent→action→child linkage,
  evidence scope, audit status, and split lineage.
- Build contamination-resistant operator-family and source-lineage splits.
- Establish a reproducible open-weight training baseline, then compare frozen,
  SFT, and GRPO variants under a declared compute budget.
- **Gate:** no RSI claim from training loss or in-distribution `Pass@1`; require
  held-out operator/code-family improvement at matched search budget and
  independent replication.

### Phase 5 — 验证轨迹数据集与 SFT/GRPO

- 版本化轨迹 schema，保存 parent→action→child 关联、证据范围、审计状态与
  split lineage。
- 建立抗污染的算子家族与源码 lineage 切分。
- 建立可复现开源权重训练 baseline，再在声明算力预算下比较 frozen、SFT、
  GRPO。
- **门禁：**不能依据训练 loss 或分布内 `Pass@1` 宣称 RSI；必须在匹配搜索预算
  下证明留出算子/代码家族提升并独立复现。

### Phase 6 — Downstream SWE transfer and RouteInfra integration

- Apply the validated method to selected real-project hotspots only after the
  controlled operator study.
- Reuse RouteInfra benchmark/evidence adapters and preserve each upstream
  repository's build, ABI, license, integration, and regression requirements.
- Feed verified, privacy-reviewed outcomes back to RouteInfra's kernel
  registry/autotuning and evidence surfaces only through explicit adapters.
- **Gate:** source-level proof, project integration, performance, and licensing
  claims each have separate receipts.

### Phase 6 — 下游 SWE 迁移与 RouteInfra 融合

- 受控算子实验之后，再将已验证方法用于真实项目热点。
- 复用 RouteInfra benchmark/evidence adapter，并保留上游仓库的构建、ABI、
  许可证、集成与回归要求。
- 只有通过显式 adapter，才把验证且完成隐私审查的结果反馈到 RouteInfra
  kernel registry/autotuning 与 evidence 层。
- **门禁：**源码级证明、项目集成、性能和许可证主张分别需要独立 receipt。

## 8. Claims and boundaries
## 8. 主张与边界

RouteInfra can currently claim that it has a reusable performance-evolution
seed, sandboxed local candidate evaluation, explicit assurance lanes, an
append-only receipt store, and a tested matched-budget scaling analyzer. It
can also report the existing local GEMM pilots exactly as recorded.

RouteInfra 当前可以主张：已有可复用的 performance-evolution 研究种子、隔离的
本地候选评估、显式 assurance lane、append-only receipt store，以及经过测试的
预算匹配扩展分析器；也可以按原记录报告现有本地 GEMM pilot。

It cannot yet claim that weak-verifier scaling collapse exists generally,
that dual-oracle search restores log-linear scaling, that a general automatic
MLIR/Polygeist→Z3/ISL/Alive2 proof bridge exists, that arbitrary source
equivalence is proved, that the proposed benchmark matrix has run, that
Figure 1/2/3 results exist, or that a GRPO generation improves OOD kernel
optimization. These are the target questions and gates.

当前尚不能主张：弱验证器扩展坍塌具有普遍性；双神谕搜索恢复了对数线性扩展；
已有通用自动 MLIR/Polygeist→Z3/ISL/Alive2 证明桥；任意源码等价已获证明；
拟议基准矩阵已跑完；Figure 1/2/3 结果已经存在；或 GRPO 代际已提升 OOD
kernel 优化。这些仍是待回答的问题与门禁。

The aim is not to shrink RouteInfra into a single benchmark paper. The project
keeps its original inference-infrastructure code and research, reuses those
systems wherever they provide real execution/evidence substrate, and adds
this optimization loop as a route to an evidence-driven, self-improving
infrastructure.

目标不是把 RouteInfra 缩成一篇单 benchmark 论文。项目保留原有推理基础设施
代码与研究；凡其能提供真实执行/证据底座之处优先复用，并将该优化闭环作为
构建证据驱动、自我改进基础设施的一条路径。
