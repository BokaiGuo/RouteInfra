# RouteInfra Dual-Oracle Performance Evolution
# RouteInfra 双神谕性能进化研究方案

> **Status: research program with an initial executable harness slice.** This
> document preserves the research program in the supplied LLM+ReAct/HPC
> proposal and maps it onto RouteInfra's existing execution, compiler,
> hardware, benchmark, and evidence surfaces. The local harness can execute
> sandboxed stage commands, validate MLIR, check declared Z3 obligations, and
> compare candidate/baseline wall time. A model-backed coding agent, trusted
> source-to-obligation frontend, hardware-counter profiler, durable trial
> store, and the broader experiments below are not implied by that slice.
> Every hypothesis remains falsifiable; capability claims require their own
> artifact and evidence.
>
> **状态：研究方案 + 首个可执行 harness 切片。** 本文完整保留用户提供的
> LLM+ReAct/HPC 研究方案论证主线，并将其映射到 RouteInfra 现有执行、编译、
> 硬件、benchmark 和 evidence 模块。当前本地 harness 可隔离运行候选阶段命令、
> 解析 MLIR、验证显式 Z3 obligation，并比较候选与基线墙钟时间。但这不代表
> model-backed coding agent、可信 source-to-obligation 前端、硬件计数器 profiler、
> 持久化 trial store 或下文完整实验已经实现。每个能力仍须以自身 artifact 与
> evidence 验证；下文假设均可证伪。

## 1. The research in one sentence / 一句话说明研究对象

### Original insight / 原始 insight

The project begins with the following question, preserved verbatim as its
research origin:

> 请你帮我思考一下超算比赛高性能计算比赛里面的代码在提升加速比的时候，不断使用LLM去迭代，可不可以用一套特殊设计的ReAct去进行迭代？我想以此设计一个专门的coding agent来做这件事情，看看有没有相关的RSI或者harness领域在做相关的研究？比如RSI Infer

This is the originating insight—not an implementation requirement copied from
the attachment, and not a claim that the proposed agent or RSI loop already
exists. The research developed from this question: how to repeatedly use an
LLM to optimize HPC competition code for speedup through a purpose-designed
ReAct loop, and how that loop relates to test-time compute, recursive
self-improvement, and evaluation harnesses.

项目从以下问题出发。此处将其作为研究起点原样保留：

> 请你帮我思考一下超算比赛高性能计算比赛里面的代码在提升加速比的时候，不断使用LLM去迭代，可不可以用一套特殊设计的ReAct去进行迭代？我想以此设计一个专门的coding agent来做这件事情，看看有没有相关的RSI或者harness领域在做相关的研究？比如RSI Infer

这段话是研究的原始 insight，不是把附件中的所有指令直接变成本项目的实施
要求，也不表示 model-backed 专用 Agent 或 RSI 闭环已经实现。研究由此展开：能否通过专门设计
的 ReAct 循环，反复使用 LLM 优化超算竞赛代码的加速比，以及这种循环与测试时
计算、递归自我改进和评测 Harness 有何关系。

This is not three unrelated products—an SWE agent, a theorem prover, and a
kernel generator. It is a vertical method for **verified performance
engineering in real software**:

```text
repository and workload context (SWE)
  -> semantic contract and a transformable program slice
  -> candidate code/IR transformations
  -> symbolic counterexample + hardware profile feedback
  -> non-monotonic test-time search
  -> integration-tested, measured, proof-scoped optimization artifact
```

这不是 SWE Agent、定理证明器、Kernel 生成器三个互不相关的产品，而是面向
真实复杂软件的**可验证性能工程**：

```text
仓库与工作负载上下文（SWE）
  -> 语义规约与可变换程序切片
  -> 候选代码/IR 变换
  -> 符号反例 + 硬件 profile 反馈
  -> 非单调测试时搜索
  -> 经过集成测试、实测且证明范围明确的优化产物
```

The motivating scientific question is:

> **In a continuous/discrete, non-monotonic optimization space where sparse
> tests permit reward hacking, how can test-time compute (TTC) produce
> sustained growth in genuinely correct and faster solutions instead of
> saturating, collapsing, or optimizing the evaluator?**

研究所要回答的核心科学问题是：

> **在连续/离散混合、非单调且稀疏测试容易被 reward hacking 利用的优化空间
> 中，如何让测试时计算持续增加“真正正确且更快”的解，而不是很快饱和、
> 搜索坍塌或只学会欺骗评测器？**

Formal methods are not introduced only as a final safety gate. Their intended
research role is to supply structured semantic feedback—especially
counterexamples—that helps direct search. Hardware profilers supply a second,
orthogonal signal about physical bottlenecks. The combination is called
**Dual-Oracle Neuro-Symbolic Search**:

- **Symbolic Oracle**: a scoped semantic/dependence/equivalence checker that
  returns `PASS`, `FAIL + counterexample`, `UNKNOWN`, `TIMEOUT`, or
  `UNSUPPORTED`.
- **Hardware Oracle**: a benchmark/profiler path that returns performance
  distributions, resource use, and bottleneck evidence for an exact build and
  hardware context.
- **Search controller**: Profile-Guided ReAct plus MAP-Elites, UCB-style
  selection, negative memory, and a bounded stepping-stone pool.
- **SWE integration layer**: identifies a real hotspot, recovers contracts and
  call-site constraints, and checks the resulting patch in the containing
  project.

形式化方法在这里不只是最终安全门禁；它还要提供结构化语义反馈，尤其是
counterexample，以指导搜索。硬件 profiler 则提供正交的物理瓶颈信号。二者
构成 **Dual-Oracle Neuro-Symbolic Search（双神谕神经符号搜索）**：

- **符号神谕**：有明确适用范围的语义、依赖或等价检查器，返回
  `PASS`、`FAIL + counterexample`、`UNKNOWN`、`TIMEOUT` 或 `UNSUPPORTED`。
- **硬件神谕**：对精确构建产物和硬件上下文返回性能分布、资源占用及瓶颈
  证据。
- **搜索控制器**：Profile-Guided ReAct、MAP-Elites、UCB 类选择、失败记忆和
  有界结构性铺垫孵化池。
- **SWE 集成层**：定位真实热点、恢复契约与调用约束，并在原项目上下文中
  验证最终 patch。

The scientific claim is not that formal verification “eliminates reward
hacking” or that arbitrary HPC code can be proved. The research claim to test is
narrower: **when a transformation falls within a declared verifier's semantic
scope, structured symbolic feedback may improve search efficiency and reduce
the fraction of invalid candidates promoted as wins; hardware evidence then
distinguishes legal transformations from useful ones.** For unsupported code,
the system must expose the weaker assurance level rather than silently treating
it as proved.

本文不预设“形式化验证彻底消除 reward hacking”，也不预设任意 HPC 代码都
可被证明。需要验证的研究主张更窄：**当变换位于指定验证器的适用语义范围
内时，结构化符号反馈可能提高搜索效率、减少被误判为性能胜利的无效候选；
硬件证据再区分语义合法与实际有用。** 对超出验证范围的代码必须明确展示
较弱保证级别，不能静默地当作已证明。

## 2. Why this belongs in RouteInfra / 为什么融入 RouteInfra

RouteInfra already contains pieces that this research needs, but they are
infrastructure surfaces—not a completed optimizer:

| Research need | Existing RouteInfra surface | Reuse boundary |
| --- | --- | --- |
| Model/operator execution graph | `routeinfra/ir/` (`RouteGraph`, frontend, passes, compiler, executor, parity) | Use RouteIR where model/operator execution is representable; do not imply arbitrary C++/CUDA source is already lifted. |
| Kernel variants and tuning | `routeinfra/ir/kernels.py` (`KernelRegistry`, `KernelAutotuner`, `KernelTuningReceipt`) | Reuse registration, candidate constraints, numerical comparison, and tuning receipt concepts; extend rather than fork. |
| Reproducible measurements | `routeinfra/benchmark/` (`harness.py`, evidence, compare, report, validator) | Reuse hardware/model/git provenance and benchmark records; add optimization-trial and profiler-card schemas. |
| Capability/evidence states | `routeinfra/contracts.py`, `routeinfra/evidence/` | Reuse explicit state/failure/evidence language; distinguish proof scope from runtime evidence. |
| Execution composition and device facts | plugin, composition, device discovery and receipt modules | Bind a performance result to exact device, driver, runtime, component, topology, and build. |
| Existing research backend | FusionInfer, native kernels, scheduler, KV and batching | Use as the first RouteInfra-owned end-to-end optimization target, without abandoning inference routing or Program OS work. |

RouteInfra already offers relevant substrate, not a complete general-purpose
HPC optimizer. In particular, the current RouteIR frontend supports selected
model graphs; it is not a general C/C++/CUDA-to-proof compiler. The research
module should consume existing RouteInfra APIs and receipts, and add the missing
search/oracle/evaluation layers behind narrow interfaces.

### Implemented research seed / 已实现的研究种子

The current checkout now contains a deliberately small, reusable seed at
`routeinfra/research/performance_evolution/`:

- `contracts.py` defines explicit symbolic outcomes and separates formal from
  empirical-only assurance lanes.
- `archive.py` implements best-per-niche MAP-Elites retention, deterministic
  UCB-style parent choice, bounded structural-step incubation, and evidence
  admission checks.
- `search.py` implements the bounded parent→diagnose→propose→evaluate→archive
  loop behind swappable agent/evaluator interfaces.
- `funnel.py` enforces build→correctness→symbolic→hardware→integration order,
  short-circuits failed/unknown proof-gated candidates, and keeps empirical-only
  results in a distinct assurance lane.
- Focused tests exercise fail-closed admission, proof-scope requirements,
  lane separation, niche retention, stepping-stone selection, search-loop
  transitions, and funnel short-circuit behavior.

The research loop now has an executable local path: constrained model-backed
patch proposal, content-addressed candidate artifacts, bubblewrap-isolated
build/correctness/integration commands, MLIR parsing, bounded SMT-LIB checking,
baseline comparison, and a manifest-driven CLI. SQLite stores experiment
identity and immutable evaluation/failure-event records; the CLI keeps exact
seed, baseline, and proposed artifact trees for later inspection. Profile
receipts fingerprint the commands, limits, host CPU/platform, and available GPU
identity. Its current profile is repeated process
wall-time comparison, not kernel-level hardware-counter profiling. The archive
is reconstructed per run rather than resumed from storage. SMT-LIB obligations
are supplied by the experiment and are not automatically derived from arbitrary
source code, so this path does not yet establish general source equivalence.
The existing `routeinfra/core/optimization/` remains the inference graph
optimization module; the research module is kept separate and should reuse
RouteInfra's RouteIR, `KernelAutotuner`, benchmark and receipt modules at the
adapter seams.

当前 checkout 已在 `routeinfra/research/performance_evolution/` 落下一份刻意保持
小而可复用的研究种子：

- `contracts.py` 定义显式符号结果，并区分 formal 与 empirical-only 保证通道。
- `archive.py` 实现每个 niche 保留最优候选、确定性 UCB 类父节点选择、有界
  structural-step 孵化和证据准入检查。
- `search.py` 实现可替换 Agent/evaluator 接口后的
  parent→diagnose→propose→evaluate→archive 有界循环。
- `funnel.py` 强制 build→correctness→symbolic→hardware→integration 顺序；
  proof-gated 候选在失败/unknown 时短路，empirical-only 结果保持独立通道。
- 专项测试覆盖 fail-closed 准入、证明范围、通道隔离、niche 保留、
  stepping-stone 选择、搜索状态流转和 funnel 短路。

研究闭环目前已有可执行的本地路径：受限的模型补丁提案、内容寻址候选产物、
bubblewrap 隔离的构建/正确性/集成命令、MLIR 解析、有界 SMT-LIB 检查、基线
对比和 manifest CLI。SQLite 保存实验身份与 append-only evaluation receipts；
CLI 同时保留精确 seed、baseline 与候选源码树；receipt 记录命令、资源限制、
主机 CPU/平台及可探测 GPU 身份的 fingerprint。当前 profiler 是重复进程 wall-time 对比，
不是 kernel 级硬件计数器 profiler；archive 每次运行重建，尚不能从存储恢复搜索
状态。SMT-LIB obligation 由实验输入提供，不会自动从任意源码推导，因此当前
路径不构成通用源码等价证明。既有 `routeinfra/core/optimization/` 仍负责推理图
优化；研究模块与其分开，并在 adapter seam 复用 RouteIR、`KernelAutotuner`、
benchmark 和 receipt 模块。

RouteInfra 已有这项研究所需的部分底座，但它们是基础设施接口，不代表优化器
已经完成：

| 研究需要 | RouteInfra 现有接口 | 复用边界 |
| --- | --- | --- |
| 模型/算子执行图 | `routeinfra/ir/`（`RouteGraph`、frontend、passes、compiler、executor、parity） | 对可表示的模型/算子执行图使用 RouteIR；不能暗示任意 C++/CUDA 源码已经能提升为 IR。 |
| Kernel 变体与调优 | `routeinfra/ir/kernels.py`（`KernelRegistry`、`KernelAutotuner`、`KernelTuningReceipt`） | 复用注册、候选约束、数值比较和调优 receipt 概念，以扩展为主，不另起炉灶。 |
| 可复现测量 | `routeinfra/benchmark/`（harness、evidence、compare、report、validator） | 复用设备/模型/git 来源与 benchmark 记录；新增优化试验和 profiler-card schema。 |
| 能力与证据状态 | `routeinfra/contracts.py`、`routeinfra/evidence/` | 复用明确的状态/失败/证据表达；形式证明范围必须与运行时证据分开。 |
| 执行组合与设备事实 | plugin、composition、device discovery 与 receipt 模块 | 将性能结果绑定到精确设备、驱动、runtime、组件、拓扑和构建产物。 |
| 原有研究后端 | FusionInfer、native kernels、scheduler、KV 与 batching | 作为 RouteInfra 自有的首个端到端优化目标，同时保留推理路由和 Program OS 主线。 |

RouteInfra 已提供相关底座，但还不是通用 HPC 优化器。特别是，当前 RouteIR
前端支持选定的模型图，不是通用 C/C++/CUDA 到证明的编译器。研究模块应通过
窄接口消费现有 API 和 receipts，并补齐搜索、神谕与评测层。

The new work should be additive and modular, for example:

```text
routeinfra/
  optimization/
    contracts.py          # candidate, objective, oracle result, trial receipt
    search.py             # Profile-Guided ReAct orchestration interface
    archive.py            # MAP-Elites, UCB selection, stepping-stone pool
    diagnostics.py        # bounded JSON profiler/symbolic diagnostic cards
    funnel.py             # staged evaluation policy
  verification/
    protocol.py            # verifier protocol and scoped outcomes
    adapters/              # later: MLIR/ISL, Alive2, Z3, Lean, sanitizers
```

This is a target decomposition, not a claim those files exist today. Existing
benchmarking, RouteIR, kernel tuning, plugin, and evidence code should be
adapted through small interfaces rather than copied into a parallel framework.

建议新增模块保持增量、分层，例如：

```text
routeinfra/
  optimization/
    contracts.py          # candidate、目标、神谕结果、试验 receipt
    search.py             # Profile-Guided ReAct 编排接口
    archive.py            # MAP-Elites、UCB 选择、stepping-stone 池
    diagnostics.py        # 有界 JSON profiler/符号诊断卡
    funnel.py             # 分级评测策略
  verification/
    protocol.py           # 验证器接口与有范围的结果状态
    adapters/             # 后续：MLIR/ISL、Alive2、Z3、Lean、sanitizer
```

这是目标拆分，不是声称这些文件已经存在。应通过小接口扩展现有
benchmarking、RouteIR、kernel tuning、plugin 和 evidence 代码，避免复制出一套
平行框架。

## 3. Research lineage and the proposed shift / 研究脉络与方法切换

The supplied proposal places this work alongside inference-time evolutionary
optimization (e.g. AlphaEvolve-like loops), GPU-kernel coding agents, agent
self-modification, and performance-oriented benchmarks. Its proposed synthesis
is not merely “combine an LLM with Z3 and a profiler”:

1. **From pass/fail to counterexample-guided search.** A failed candidate should
   return a concrete violating shape, index, dependency, or input where the
   verifier can produce one. The counterexample is a structured search signal,
   not merely a rejection.
2. **From scalar best-so-far to quality-diversity search.** Optimization is
   non-monotonic: transformations such as AoS→SoA may temporarily regress
   before a later SIMD/kernel change pays off. Preserve useful structural
   diversity instead of retaining only the fastest artifact.
3. **From source-only code generation to a semantic bridge.** Real repository
   context identifies contracts and integration constraints; an IR slice
   provides the tractable representation on which selected formal checks can
   operate.
4. **From raw profiler dumps to compact diagnostic cards.** Deterministic
   extraction maps large tool outputs to typed metrics, uncertainty, bottleneck
   labels, and supported action-space hints.
5. **From one-shot inference-time search to an optional RSI data loop.** Search
   trajectories may later become training data, but the claim that this
   improves model weights is a separate, higher-risk experiment—not an MVP
   assumption.

用户提供的方案把研究放在 inference-time evolutionary optimization
（如 AlphaEvolve 类循环）、GPU kernel coding agent、Agent 自我修改和性能
基准的交叉位置。提出的综合方法不只是“把 LLM、Z3 和 profiler 放在一起”：

1. **从 pass/fail 走向反例引导搜索。** 候选失败时，验证器若能产生具体反例，
   应返回违规 shape、index、依赖或输入。反例是结构化搜索信号，不只是拒绝。
2. **从单一当前最优走向质量—多样性搜索。** 优化并非单调：AoS→SoA 可能
   先退化，后续 SIMD/kernel 变换才获益。需要保留有价值的结构多样性，而非
   只留最快版本。
3. **从只生成源码走向语义桥梁。** 真实仓库上下文恢复契约与集成约束；IR
   切片提供可执行特定形式化检查的可处理表示。
4. **从原始 profiler 输出走向紧凑诊断卡。** 通过确定性提取，把庞大工具输出
   转成带类型的指标、不确定度、瓶颈标签和受支持的动作空间提示。
5. **从一次性 inference-time 搜索走向可选 RSI 数据环。** 搜索轨迹未来可转成
   训练数据，但“这会提升模型权重能力”是独立且风险更高的实验，不是 MVP
   前提。

The strongest proposed methodological contribution is therefore:

> **Dual-Oracle Neuro-Symbolic Test-Time Evolution (NS-TTE): use scoped
> symbolic counterexamples as structured semantic feedback and hardware
> profiles as physical feedback; use quality-diversity search to retain
> non-monotonic stepping stones; connect the result back to a real repository
> through a progressively verified IR/integration pipeline.**

所提出的方法论核心可表述为：

> **双神谕神经符号测试时进化（NS-TTE）：以有范围的符号反例作为语义反馈，
> 以硬件 profile 作为物理反馈；用质量—多样性搜索保留非单调优化的垫脚石；
> 再通过渐进验证的 IR/集成流水线把结果接回真实代码库。**

This claim must be sharpened by experiments. “Zero-noise critic,” “dense
feedback,” “scaling restoration,” and “RSI” are research hypotheses or
aspirational descriptions, not established properties. In particular, symbolic
feedback is only as informative as its model and assumptions; a counterexample
to an abstraction is not automatically a counterexample to the concrete
program.

该主张仍需通过实验进一步收敛。“零噪声批评家”“密集反馈”“恢复 scaling”
和“RSI”均是研究假设或目标性表述，不是既成事实。符号反馈的信息量受模型
与前置假设限制；抽象模型中的 counterexample 也不自动等于具体程序的反例。

## 4. Candidate object and evidence model / 候选解与证据模型

The search unit is a **candidate artifact with lineage**, not an untracked text
completion:

```text
CandidateArtifact
  candidate_id, parent_ids, source_revision, patch_digest
  target_symbol / RouteIR graph and region
  compiler flags, runtime composition, target device
  declared transformation and structural-step label
  contract/spec version and assumptions
  build artifact digest
```

Each trial should produce a versioned `OptimizationTrialReceipt` containing:

- exact parent/candidate/source/patch/build identities;
- model identity used by the coding agent only when policy permits, prompt
  template/version and token/call budget for reproducibility;
- hardware snapshot, topology, driver, compiler, runtime, flags and environment;
- each funnel stage's state, duration, tool version, logs/artifact digests;
- verifier outcome and **proof scope**: representation, assumptions, bounds,
  supported semantics, solver status and counterexample digest;
- numerical validation results: element-wise mixed tolerance, relative L2,
  finite-value checks, domain invariants where defined;
- benchmark repetitions, warmup, median, distribution/variance, CV, baseline
  identity and speedup uncertainty;
- profiler raw artifact digest and normalized `DiagnosticCard`;
- integration/ABI/test/sanitizer results;
- final promotion status and every rejection reason.

搜索单位是带 lineage 的**候选产物**，不是不留痕迹的一次文本补全：

```text
CandidateArtifact
  candidate_id、parent_ids、source_revision、patch_digest
  target_symbol / RouteIR graph 与 region
  编译参数、运行时组合、目标设备
  声明的变换与 structural-step 标签
  contract/spec 版本及假设
  build artifact digest
```

每次试验应产生版本化 `OptimizationTrialReceipt`，记录：

- 精确的父候选、候选、源码、patch 和 build 身份；
- coding agent 模型（在策略允许时）、prompt 模板/版本和 token/调用预算；
- 硬件快照、拓扑、driver、compiler、runtime、flags 与环境；
- 每一漏斗阶段的状态、耗时、工具版本、日志/产物摘要；
- 验证器结果和**证明范围**：表示、假设、边界、支持语义、求解器状态及
  counterexample 摘要；
- 数值验证：逐元素混合容差、relative L2、有限值检查及已定义的领域不变量；
- benchmark 次数、warmup、median、分布/方差、CV、基线身份和 speedup 不确定度；
- profiler 原始产物 digest 与归一化 `DiagnosticCard`；
- 集成/ABI/test/sanitizer 结果；
- 最终晋级状态与所有拒绝原因。

The symbolic result is not a Boolean. At minimum:

| Outcome | Meaning | Search/evaluation consequence |
| --- | --- | --- |
| `PASS` | The declared property was proved for the encoded model under recorded assumptions and supported semantics. | May proceed to the next stage within that scope; never infer whole-program or hardware correctness. |
| `FAIL` | A violation was established; a concrete counterexample may be available. | Return the counterexample and its model/scope to diagnosis; do not profile as a verified win. |
| `UNKNOWN` | Solver cannot decide. | Preserve as unknown; never coerce to pass. May enter a separately labelled empirical-only lane if policy allows. |
| `TIMEOUT` | Resource budget expired. | Record budget and partial artifacts; do not claim proof or failure. |
| `UNSUPPORTED` | The construct/property is outside the adapter's supported semantics. | Route to another proof layer or empirical assurance lane; never silently skip the obligation. |
| `NOT_APPLICABLE` | No formal property was declared for this candidate class. | Permitted only under an explicit task policy, visibly distinct from proof-backed results. |

符号结果不能只是 Boolean，至少需要下列状态：

| 结果 | 含义 | 搜索/评测后果 |
| --- | --- | --- |
| `PASS` | 在记录的假设和支持语义内，证明了所编码模型的指定性质。 | 可在该证明范围内进入下一阶段；不能推导出整个程序或硬件正确。 |
| `FAIL` | 已确认违反性质；可能产生具体反例。 | 将反例及其模型/范围反馈给诊断；不能作为“已验证胜利”进入 profiling。 |
| `UNKNOWN` | 求解器无法判定。 | 保持 unknown，绝不能转成 pass。若策略允许，可进入明确标注的纯实证通道。 |
| `TIMEOUT` | 资源预算耗尽。 | 记录预算与部分产物；不能宣称证明或失败。 |
| `UNSUPPORTED` | 构造/性质超出 adapter 支持语义。 | 转其他验证层或实证保证通道；不能静默跳过义务。 |
| `NOT_APPLICABLE` | 此候选类型未声明形式化性质。 | 仅在显式任务策略下允许，且必须与证明支持结果区分。 |

## 5. Profile-Guided ReAct state machine / Profile-Guided ReAct 状态机

The specialized loop replaces a linear “think, edit, repeat” interaction with
an archived, budgeted state machine. Each attempt receives the selected
parent's source, structured profiler/symbolic cards, relevant repository slice,
and prior failed hypotheses. It proposes a diagnosis and a small number of
testable hypotheses, ideally changing one primary optimization primitive at a
time.

特化循环用有档案、有预算的状态机替代线性的“思考—修改—重复”。每次尝试
读取所选父候选源码、结构化 profiler/符号诊断卡、相关仓库切片及历史失败
假设；先提出诊断和少量可测试假设，尽量一次只改变一个主要优化原语。

| State | Work | Transition |
| --- | --- | --- |
| `SELECT_PARENT` | Select a verified/eligible archive or incubator candidate using MAP-Elites coverage plus UCB-style exploration; exclude exhausted or policy-ineligible nodes. | Always to `DIAGNOSE`, or stop on budget exhaustion. |
| `DIAGNOSE` | Read the parent, repository context, compiler reports, prior failures and diagnostic cards. Classify likely compute-, memory-, latency-, synchronization-, communication- or launch-bound behavior, with evidence and uncertainty. | Valid evidence-linked hypothesis to `PATCH`; insufficient data to `PROFILE`/instrument or end trial. |
| `PATCH` | Generate a bounded patch or IR transformation, declare expected effect, assumptions, compiler flags and whether it is a structural stepping stone. | To `BUILD_VERIFY`. |
| `BUILD_VERIFY` | Apply only to an isolated candidate worktree/sandbox; compile and run fast correctness, interface and anti-cheat checks. | Failure to `DIAGNOSE` with compact logs/counterexample, bounded retry count; pass to `SYMBOLIC_VERIFY`. |
| `SYMBOLIC_VERIFY` | Run applicable equivalence, bounds, dependence, UB, numerical or concurrency checks; preserve exact scope and solver outcome. | `FAIL` with counterexample to `DIAGNOSE`; `UNKNOWN/TIMEOUT/UNSUPPORTED` to explicitly configured fallback or reject; scoped `PASS` to `PROFILE_BENCH`. |
| `PROFILE_BENCH` | Run stable benchmark repetitions and the relevant CPU/GPU profiler, only after configured gates. | To `ARCHIVE_UPDATE`, with noise invalidation/retry if needed. |
| `ARCHIVE_UPDATE` | Compute objective and behavioral niche; store candidate, receipt, profiler card and failure lessons; update best and stepping-stone pool. | Return to `SELECT_PARENT`, or finalize on budget. |
| `INTEGRATION_GATE` | For promotion candidates, run full project tests, ABI/API checks, sanitizers, hidden cases and reproducibility checks. | Promote only with a complete scoped receipt; otherwise retain rejection/experimental state. |

| 状态 | 工作 | 转移 |
| --- | --- | --- |
| `SELECT_PARENT` | 结合 MAP-Elites 覆盖度和 UCB 类探索，选择符合策略的 verified/archive 或孵化候选；排除耗尽或无资格节点。 | 进入 `DIAGNOSE`；预算耗尽时停止。 |
| `DIAGNOSE` | 阅读父候选、仓库上下文、编译报告、历史失败与诊断卡。基于证据和不确定度，判断可能是 compute、memory、latency、sync、communication 或 launch bound。 | 有效且有证据支撑的假设进入 `PATCH`；信息不足则 profile/补仪表或结束该试验。 |
| `PATCH` | 生成受限 patch/IR 变换，声明预期效果、假设、编译参数及是否为结构性垫脚石。 | 进入 `BUILD_VERIFY`。 |
| `BUILD_VERIFY` | 仅在隔离候选 worktree/sandbox 中应用；编译并执行快速正确性、接口与反作弊检查。 | 失败时携压缩日志/反例返回 `DIAGNOSE`，重试次数有限；通过后进 `SYMBOLIC_VERIFY`。 |
| `SYMBOLIC_VERIFY` | 执行适用的等价、边界、依赖、UB、数值或并发检查；保留证明范围与求解器结果。 | `FAIL` 携反例返回诊断；`UNKNOWN/TIMEOUT/UNSUPPORTED` 进入显式配置的降级通道或拒绝；范围内 `PASS` 进入 `PROFILE_BENCH`。 |
| `PROFILE_BENCH` | 执行稳定的重复 benchmark 和相关 CPU/GPU profiler；仅在策略门禁通过后运行。 | 带性能卡进入 `ARCHIVE_UPDATE`；噪声超限则使测量无效并重试。 |
| `ARCHIVE_UPDATE` | 计算目标和行为 niche；存候选、receipt、profiler 卡与失败经验；更新全局最优和 stepping-stone 池。 | 返回 `SELECT_PARENT` 或预算到期后结束。 |
| `INTEGRATION_GATE` | 对晋级候选运行完整项目测试、ABI/API 检查、sanitizer、隐藏用例和复现检查。 | 只有完整且范围明确的 receipt 才能晋级；否则保留拒绝/实验状态。 |

The coding model's proposal is untrusted. It cannot modify the immutable
evaluation harness, baseline, hidden inputs, timing code, verifier policy, or
its own score. Commands and patches must be constrained by an external
orchestrator; model-generated shell strings must not be executed with ambient
privileges. The initial product slice should not include autonomous unrestricted
repository mutation.

Coding model 的提案是不可信输入。它不能改只读评测 Harness、基线、隐藏输入、
计时逻辑、验证器策略或自己的评分。命令与 patch 必须由外部编排器限制；
不能以宿主环境权限直接执行模型生成的 shell 字符串。首期不应包含不受限的
自主仓库修改。

### 5.1 Tool contract and diagnostic cards / 工具契约与诊断卡

The original proposal's tools map to typed RouteInfra operations:

- `inspect_hotspot(file, symbol, include_compiler_report)` returns a bounded
  source slice, call-chain/contract references, benchmark identity and compiler
  optimization report.
- `apply_optimization(patch, flags, hypothesis)` creates an immutable trial
  candidate and starts only the cheap funnel stages.
- `run_deep_profile(build_id, metric_set)` requires a build identity and
  passed policy gates; it returns raw artifact references plus normalized data.
- `query_archive_lessons(parent_id, top_k, include_failures)` returns prior
  accepted/rejected hypotheses and outcome scope, not untrusted code to apply
  blindly.

原方案的工具可映射成有类型的 RouteInfra 操作：

- `inspect_hotspot(file, symbol, include_compiler_report)` 返回有长度限制的源码
  切片、调用链/契约引用、benchmark 身份和 compiler 优化报告。
- `apply_optimization(patch, flags, hypothesis)` 创建不可变 trial candidate，
  只启动低成本漏斗阶段。
- `run_deep_profile(build_id, metric_set)` 要求 build 身份及策略门禁已通过；
  返回原始产物引用和归一化数据。
- `query_archive_lessons(parent_id, top_k, include_failures)` 返回历史成功/失败
  假设及结果范围，而非让模型盲目套用不可信代码。

A diagnostic card should be compact enough for model context, but not discard
provenance or uncertainty. A card can contain:

```json
{
  "schema_version": "1",
  "candidate_id": "…",
  "measurement_state": "valid",
  "runtime_ms": {"median": 42.8, "p95": 43.7, "cv_pct": 1.4, "n": 7},
  "speedup": {"estimate": 1.12, "baseline_receipt": "…"},
  "hardware_class": "cpu",
  "bottleneck_hypotheses": [
    {"class": "memory_bandwidth", "confidence": 0.74, "evidence": ["…"]}
  ],
  "key_metrics": [
    {"name": "ipc", "value": 0.62, "unit": "instructions/cycle", "source": "perf"}
  ],
  "compiler_notes": ["loop vectorization missed: possible dependence"],
  "symbolic": {
    "status": "fail",
    "property": "tile_transform_preserves_dependences",
    "scope_digest": "…",
    "counterexample_digest": "…"
  },
  "allowed_action_families": ["tiling", "layout", "vectorization"],
  "limitations": ["LLC counter unavailable on this CPU"]
}
```

诊断卡应足够紧凑以进入模型上下文，但不能丢失来源和不确定度。可包括：

```json
{
  "schema_version": "1",
  "candidate_id": "…",
  "measurement_state": "valid",
  "runtime_ms": {"median": 42.8, "p95": 43.7, "cv_pct": 1.4, "n": 7},
  "speedup": {"estimate": 1.12, "baseline_receipt": "…"},
  "hardware_class": "cpu",
  "bottleneck_hypotheses": [
    {"class": "memory_bandwidth", "confidence": 0.74, "evidence": ["…"]}
  ],
  "key_metrics": [
    {"name": "ipc", "value": 0.62, "unit": "instructions/cycle", "source": "perf"}
  ],
  "compiler_notes": ["loop vectorization missed: possible dependence"],
  "symbolic": {
    "status": "fail",
    "property": "tile_transform_preserves_dependences",
    "scope_digest": "…",
    "counterexample_digest": "…"
  },
  "allowed_action_families": ["tiling", "layout", "vectorization"],
  "limitations": ["LLC counter unavailable on this CPU"]
}
```

The card's bottleneck diagnosis is an evidence-linked hypothesis, not ground
truth. Metric availability differs by device and permission; unavailable,
multiplexed, or low-confidence counters must be represented as such. Never
fabricate a profiler metric or let a heuristic diagnosis masquerade as a direct
measurement.

诊断卡中的瓶颈归因是与证据关联的假设，不是事实本身。不同设备/权限可用指标
不同；不可用、multiplexed 或低置信度计数器都要明确表示。不能伪造 profiler
指标，也不能把启发式归因包装成直接测量。

## 6. Harness: correctness, anti-gaming, and measurement / Harness：正确性、防作弊与测量

The harness is a core research instrument. The optimization agent must not
control the evaluation surface used to reward it.

Harness 是研究的核心测量仪器。优化 Agent 不得控制用于奖励它的评测面。

### 6.1 Progressive correctness checks / 渐进正确性检查

- Compare outputs with a trusted baseline/reference using element-wise mixed
  tolerance, e.g. `abs(y - ref) <= atol + rtol * abs(ref)`.
- Also check relative L2 error, shape/layout, all required outputs, and reject
  NaN/Inf. Tolerances are operation-, dtype-, and domain-specific; do not copy
  one global FP32/FP64 threshold into every kernel.
- For scientific workloads, add invariants when meaningful (mass/energy,
  conservation, residuals), with declared tolerances and input regimes.
- Test boundary and irregular sizes, non-power-of-two dimensions, strides,
  empty/small/large cases, varied iteration counts and randomized hidden inputs.
- Run concurrency/data-race and memory-safety tools where supported. A passing
  sanitizer is evidence only for tested executions and tool coverage, not a
  universal race-freedom proof.
- Include ABI/API and upstream integration checks; local kernel parity alone is
  not enough for a complex codebase patch.

- 使用可信基线/参考实现做逐元素混合容差比较，例如
  `abs(y - ref) <= atol + rtol * abs(ref)`。
- 同时检查 relative L2、shape/layout、所有必需输出并拒绝 NaN/Inf。容差取决于
  算子、dtype 和领域；不能把单一 FP32/FP64 阈值复制到所有 kernel。
- 对适用科学计算加入领域不变量（质量/能量守恒、残差等），并声明容差与输入
  范围。
- 覆盖边界和不规则尺寸、非 2 次幂、stride、空/小/大输入、不同迭代次数及随机
  隐藏输入。
- 在支持的平台运行并发/数据竞争与内存安全工具。Sanitizer 通过只证明其测试
  执行和工具覆盖范围内的证据，不等于普遍无竞争证明。
- 执行 ABI/API 和上游集成检查；复杂仓库 patch 不能只凭 kernel 局部 parity。

### 6.2 Anti-reward-hacking controls / 反 reward-hacking 控制

The supplied proposal identifies plausible attack/failure modes: reducing loop
iterations, skipping boundaries, hard-coding benchmark outputs, exploiting
dead-code elimination, changing tolerances or timers, weakening synchronization,
and specializing to visible test sizes. Defense is layered:

用户方案指出了可能的作弊/失败方式：减少循环次数、漏掉边界、硬编码 benchmark
结果、利用死代码消除、修改容差或计时器、削弱同步，以及针对公开尺寸特化。
防护应分层实现：

1. Keep evaluator, baseline, timer, input generator, scoring code and hidden
   tests outside the candidate's writable patch surface. Build immutable
   evaluator objects separately where the toolchain permits.
2. Give each candidate an isolated checkout/container, resource quotas, no
   ambient credentials/network access by default, hard timeout and OOM limits.
3. Use randomized/held-out inputs and dimensions, vary iteration counts and
   validate outputs after timing. A checksum/observable output helps prevent
   dead-code elimination, but must not itself dominate the measured region.
4. Check the diff against an explicit allowed-file/symbol/IR-region policy;
   verify evaluator and baseline digests before and after the run.
5. Run sanitizer and hidden integration gates on promotion candidates; sample
   checks throughout search to detect regressions and evaluator gaming.
6. Log every gate result. The harness can reduce exploitable reward channels;
   it cannot promise to “completely eliminate” reward hacking.

1. 评测器、基线、计时器、输入生成器、评分代码和隐藏测试放在候选不可写区域；
   在工具链允许时将评测对象独立构建为不可变产物。
2. 每个候选用隔离 checkout/container、资源配额运行；默认不继承宿主凭证/网络
   权限，并设置硬超时与 OOM 限制。
3. 使用随机/留出输入与尺寸、变化迭代次数，并在计时后校验输出。checksum/
   可观测输出有助于防止死代码消除，但不能让校验本身主导计时区间。
4. 按显式允许文件/符号/IR region 策略检查 diff；运行前后校验评测器和基线
   digest。
5. 对晋级候选运行 sanitizer 与隐藏集成门禁；搜索期间抽样验证以发现回归和
   评测器投机。
6. 记录所有门禁结果。Harness 可以减少可利用的奖励通道，但不能承诺“彻底
   消除”reward hacking。

### 6.3 Stable benchmark protocol / 稳定 benchmark 协议

- Pin CPU affinity and NUMA placement when available; use documented
  `OMP_PROC_BIND`/`OMP_PLACES` and first-touch policy for CPU tests.
- Record actual clock/power/throttle state. Locking frequencies is
  environment-specific, often privileged, and must not be attempted
  automatically on a shared cluster. Do not modify host power settings as an
  implicit harness side effect.
- Warm up enough to separate compilation/context initialization from steady
  state. The original proposal suggests discarding two or three runs; treat
  that as an initial protocol parameter to calibrate, not a universal constant.
- Repeat measurements (the proposal uses seven as an example), report median
  and spread/CV, and mark noisy runs invalid/retry according to a preregistered
  threshold. Do not silently drop inconvenient samples.
- Report confidence/uncertainty and compare only artifacts measured under
  compatible hardware, software, inputs and load. A `3% CV` cutoff is a
  candidate protocol setting to validate, not a universal truth.
- Separate cheap timing from expensive profiling where possible; profiling
  counters can perturb runtime.

- 在可用时固定 CPU affinity 和 NUMA placement；CPU 测试记录并使用已声明的
  `OMP_PROC_BIND`/`OMP_PLACES` 与 first-touch 策略。
- 记录实际时钟/功耗/throttle 状态。锁频依赖环境且常需特权；共享集群不得自动
  改宿主电源设置。Harness 不应隐式改变主机状态。
- 预热以区分编译/上下文初始化和稳态。原方案提出丢弃前两三次；应将其视为
  初始可校准参数，而非通用常数。
- 重复测量（原方案以 7 次为例），报告 median 与离散度/CV，并按预注册阈值将
  噪声过大试验标记无效/重试；不能静默删除不利样本。
- 报告置信/不确定度，只比较硬件、软件、输入和负载兼容的产物。`3% CV` 是待
  验证的候选协议设置，不是普适真理。
- 尽可能分离低成本计时和昂贵 profiling；性能计数器可能扰动运行时间。

## 7. CPU/GPU action spaces and hardware oracles / CPU/GPU 动作空间与硬件神谕

CPU and GPU optimization use different diagnostic mappings and should not be
collapsed into one generic “optimize kernel” prompt. The action set must be
constrained by the actual backend and reported evidence.

CPU 与 GPU 的诊断映射不同，不应揉成一个泛化的“优化 kernel”提示。动作集
必须受真实 backend 和观测证据约束。

| Dimension | CPU: OpenMP / MPI / SIMD | GPU: CUDA / Triton |
| --- | --- | --- |
| Main concerns | L1/L2/L3 locality, IPC, branch behavior, NUMA, false sharing, load balance, MPI communication | Coalescing, cache behavior, occupancy, register pressure/spills, shared-memory bank conflicts, warp divergence/stalls, launch and transfer overhead |
| Candidate actions | AoS↔SoA, alignment/cache-line layout, tiling, loop interchange/unrolling, vectorization/`restrict` where valid, OpenMP scheduling/collapse, NUMA placement, nonblocking MPI overlap | coalesced/vectorized loads, shared-memory tiling/padding, warp shuffle reductions, block dimensions, register/occupancy tuning, fusion, Tensor Core paths, async copy where supported |
| Evidence tools | `perf stat/record`, VTune, LIKWID, compiler vectorization reports, MPI traces | `ncu`, `nsys`, `ptxas` resource reports, CUDA events, sanitizer |
| Example diagnosis | High cache miss can motivate locality/layout hypotheses; poor scaling may indicate imbalance or false sharing; low IPC needs more evidence before attributing cause | Low load efficiency motivates access-layout inspection; scoreboard stalls may motivate ILP/prefetch; spills motivate register-footprint changes |

| 维度 | CPU：OpenMP / MPI / SIMD | GPU：CUDA / Triton |
| --- | --- | --- |
| 主要关注 | L1/L2/L3 locality、IPC、分支、NUMA、false sharing、负载均衡、MPI 通信 | coalescing、cache、occupancy、寄存器压力/spill、shared-memory bank conflict、warp divergence/stall、launch/传输开销 |
| 候选动作 | AoS↔SoA、对齐/cache-line 布局、tiling、loop interchange/unrolling、合法时 vectorization/`restrict`、OpenMP 调度/collapse、NUMA placement、非阻塞 MPI overlap | coalesced/vectorized load、shared-memory tiling/padding、warp shuffle reduction、block 尺寸、寄存器/occupancy 调优、fusion、Tensor Core、受支持时 async copy |
| 证据工具 | `perf stat/record`、VTune、LIKWID、编译器向量化报告、MPI trace | `ncu`、`nsys`、`ptxas` 资源报告、CUDA events、sanitizer |
| 诊断示例 | cache miss 高可提出 locality/layout 假设；扩展性差可调查 imbalance/false sharing；低 IPC 不能单独确定原因 | load efficiency 低可检查访问布局；scoreboard stall 可提出 ILP/prefetch 假设；spill 可尝试降低寄存器 footprint |

These are candidate hypotheses, not hard-coded causal laws. For example,
`perf` event names and availability vary by microarchitecture; `ncu` metric
names vary by GPU/tool release; counter multiplexing and profiling overhead
must be recorded. The adapter should expose metric provenance and unsupported
events, and the model should receive only recommendations consistent with the
observed device.

这些只是候选假设，不是硬编码因果定律。例如 `perf` 事件名称/可用性随微架构
不同，`ncu` 指标随 GPU/工具版本变化；必须记录 counter multiplexing 与
profiling overhead。Adapter 应暴露指标来源和 unsupported 事件，模型只收到
与实际设备一致的建议。

## 8. Non-monotonic archive: MAP-Elites, UCB, and stepping stones
## 非单调档案：MAP-Elites、UCB 与结构性铺垫

The archive must retain more than one scalar winner. Proposed niche descriptors
include memory behavior and compute/parallel behavior:

- CPU examples: cache-miss/bandwidth bands × scalar/SIMD/OpenMP/MPI strategy;
- GPU examples: memory efficiency/occupancy bands × register/spill or
  tensor-core/fusion strategy;
- IR examples: transformation-family pairs or graph/layout characteristics.

档案不应只保留一个标量最优解。候选 niche 特征可覆盖访存和计算/并行行为：

- CPU 示例：cache miss/bandwidth 分档 × scalar/SIMD/OpenMP/MPI 策略；
- GPU 示例：memory efficiency/occupancy 分档 × register/spill 或
  tensor-core/fusion 策略；
- IR 示例：变换家族组合或 graph/layout 特征。

**MAP-Elites** keeps the best eligible artifact per niche, increasing behavioral
coverage. **UCB-style parent selection** balances exploitation and exploration,
for example:

```text
score(i) = normalized_fitness(i)
         + C * sqrt(log(total_trials + 1) / (visits(i) + 1))
```

where `C` is tuned under a fixed evaluation budget. The proposal suggests
`0.5–1.0` as an initial exploration coefficient, not as a generally optimal
setting. A pure UCB formula also needs a defined reward scale and treatment of
uncertain/noisy fitness; the implementation should use confidence-aware
estimates or repeated trials where worthwhile.

**MAP-Elites** 在每个 niche 保留最优合格产物，提升行为覆盖。**UCB 类父节点
选择**平衡利用与探索，例如：

```text
score(i) = normalized_fitness(i)
         + C * sqrt(log(total_trials + 1) / (visits(i) + 1))
```

`C` 应在固定评测预算下调节。原方案提出 `0.5–1.0` 作为初始探索系数，并非
普适最优值。纯 UCB 还需定义 reward scale，并处理噪声/不确定性；实现可在
值得时使用置信感知估计或重复测量。

The **stepping-stone pool** protects explicitly declared structural changes
that are not yet faster but may unlock a later transformation. The proposal's
initial policy is:

- candidate labels itself `[STRUCTURAL_STEP]`;
- only retain if it is not catastrophically slower (example threshold:
  at least `0.85×` parent fitness);
- cap the incubator (example capacity: 3);
- grant a bounded number of descendant attempts (example: 2);
- expire it if no useful descendant appears.

These values are starting points for ablation, not universal constants. Pool
admission must still require correctness gates appropriate to the declared
assurance lane. A candidate that is not faster may be a structural stepping
stone, but it is not a performance win and must not be reported as one.

**Stepping-stone pool** 保留明确声明的结构性变换：当前还不够快，但可能为后续
优化创造条件。原方案的初始策略是：

- 候选显式标记 `[STRUCTURAL_STEP]`；
- 未出现灾难性退化才保留（示例阈值：fitness 至少为父候选的 `0.85×`）；
- 孵化池有容量上限（示例容量：3）；
- 给予有限的后代尝试机会（示例：2 次）；
- 若后代没有产生有用结果则过期淘汰。

这些数值只是消融实验起点，不是通用常数。进入孵化池仍需满足其保证通道对应
的正确性门禁。当前不快的候选可以是结构性垫脚石，但不是性能胜利，报告时
必须区分。

Each node also carries **negative memory**: failed hypotheses, failure class,
counterexample and relevant scope. It prevents repeated identical attempts on
the same parent without globally banning a transform that may work under a
different shape, device, or precondition.

每个节点还携带**失败记忆**：失败假设、失败类别、反例及适用范围。它避免同一
父节点重复尝试完全相同的方向，但不能把一个在不同 shape、设备或前置条件下
可能有效的变换全局封杀。

## 9. SWE ↔ formal ↔ kernel vertical pipeline / SWE ↔ 形式化 ↔ Kernel 纵向流水线

The user clarified that SWE, mathematics/formal methods, and kernel/compiler
optimization are not peer products. Their intended relationship is vertical:

用户明确指出 SWE、数学/形式化方法与 Kernel/compiler 优化不是并列产品，而是
纵向贯通：

1. **SWE context and hotspot localization**
   - Run a representative workload and collect self-time/top-K hotspots with
     `perf`, `nsys`, benchmark traces, or project-native tooling.
   - Slice callers/callees and recover allocation sizes, dimensions, strides,
     alias assumptions, assertions, error semantics, ABI/API constraints, and
     upstream tests.
   - Produce a source-revision-bound `OptimizationTarget` and a candidate
     contract. LLM may propose missing assumptions, but must mark them as
     hypotheses until validated.
2. **Semantic contract and IR lifting**
   - Lift only supported hot regions, not an arbitrary whole repository.
   - Preserve mapping from source locations and build flags to IR nodes.
   - Express input domain, memory regions, aliasing, loop bounds, side effects,
     floating-point mode, synchronization and observable outputs.
   - Reject incomplete or ambiguous contracts for proof-backed promotion.
3. **Optimization search**
   - Use profiler evidence to select a relevant transformation family and
     generate a bounded patch/IR rewrite.
   - Keep the original algorithm and project boundary visible to the agent;
     validate function signature, ABI and call-site assumptions.
4. **Dual-oracle verification and feedback**
   - Symbolic oracle checks the property it actually models and emits a
     counterexample if available.
   - Hardware oracle measures the exact binary on the target device and emits
     performance evidence.
   - Numerical tests/sanitizers cover properties not established symbolically.
5. **Project-level integration**
   - Rebuild using the real project configuration; run upstream unit,
     integration, hidden and ABI checks.
   - Produce a patch plus scoped proof/verification artifacts and performance
     receipt—a **proof-carrying optimization artifact**, where “proof-carrying”
     means the artifact bundle includes proof evidence and its exact scope, not
     that every property of the deployed system has been proved.

1. **SWE 上下文与热点定位**
   - 用代表性负载运行，借助 `perf`、`nsys`、benchmark trace 或项目原生工具采集
     self-time/top-K hotspot。
   - 切片调用者/被调用者，恢复分配大小、维度、stride、别名假设、assert、
     错误语义、ABI/API 约束和上游测试。
   - 生成绑定源码 revision 的 `OptimizationTarget` 与候选契约。LLM 可提出缺失
     假设，但在验证前必须标记为假设。
2. **语义契约与 IR 提升**
   - 只提升受支持的热点片段，而不是任意整个仓库。
   - 保留源码位置、构建参数到 IR 节点的映射。
   - 表达输入域、内存区域、别名、循环边界、副作用、浮点模式、同步和可观察
     输出。
   - 对 proof-backed 晋级，契约不完整或含糊时拒绝。
3. **优化搜索**
   - 用 profiler 证据选择相关变换家族，生成受限 patch/IR rewrite。
   - 让 Agent 保留原算法和项目边界上下文；验证函数签名、ABI 和调用点假设。
4. **双神谕验证与反馈**
   - 符号神谕只检查其实际建模的性质，可能时返回 counterexample。
   - 硬件神谕在目标设备测量精确 binary 并返回性能证据。
   - 对符号方法未证明的性质，使用数值测试/sanitizer 补充覆盖。
5. **项目级集成**
   - 使用真实项目配置重建，运行上游 unit、integration、hidden 与 ABI 检查。
   - 交付 patch 以及范围明确的 proof/verification artifacts 和 performance
     receipt，构成**携带证明证据的优化产物**。这里的 proof-carrying 指 bundle
     包含证明证据及范围，不意味着部署系统的每个性质都已证明。

## 10. Progressive verification bridge and TCB / 渐进验证桥梁与 TCB

The proposal correctly identifies two foundational research risks:

1. **Who validates the specification?** If the LLM invents a weak precondition
   or postcondition, a solver can “prove” the wrong theorem.
2. **How does a proof about an abstraction reach the executed binary?** A
   theorem about an index map or LLVM fragment does not automatically prove the
   CUDA/PTX/SASS binary, runtime behavior, synchronization, or integration.

方案正确识别出两个基础研究风险：

1. **谁来验证规约？** 若 LLM 编造了过弱的前置/后置条件，求解器可能只是在
   “证明”错误的定理。
2. **抽象层证明如何关联到真实执行 binary？** 对 index map 或 LLVM 片段的
   定理，不会自动证明 CUDA/PTX/SASS binary、runtime、同步或集成行为。

The proposed **Progressive Verification Pipeline** should make these boundaries
explicit:

### 10.1 Source context: Clang AST / source analysis

- Use deterministic parsers such as Clang AST (and, where useful, Polygeist or
  related frontends) to recover declarations, loops, types, call relations,
  annotations, assertions and source-to-IR provenance.
- SWE analysis may suggest hidden constraints such as `noalias` or dimension
  relations, but these are untrusted until tied to source annotations,
  allocation/call-site analysis, runtime assertions, or an explicit human
  contract.
- Runtime assertion injection can falsify assumptions on tested executions; it
  does not universally establish them.

### 10.2 Loop/access layer: MLIR Affine/Linalg + ISL/Z3

- Start with analyzable affine loop nests and explicit affine access maps.
- Derive iteration domains and read/write access relations from IR; generate
  dependence constraints for RAW/WAR/WAW and bounds.
- Validate tiling, interchange, fusion, skewing, and layout transformations
  against declared dependence and domain properties.
- If pointer aliasing, nonlinear indices, unsupported control flow, atomics or
  synchronization prevent a sound lift, return `UNSUPPORTED` or narrow the
  slice; do not fill gaps with guessed constraints.

### 10.3 LLVM instruction layer: Alive2 / SMT

- For supported LLVM IR transformations, compare pre/post fragments under the
  tool's actual semantics, including undefined-behavior constraints.
- Record boundedness, supported operations, timeout, and tool versions. Alive2
  is not a universal equivalence prover for arbitrary whole-program or
  GPU-runtime behavior.

### 10.4 Algorithm/numerics/concurrency layers

- Lean may establish high-level algorithmic lemmas (e.g., a recurrence or
  blocked formulation) when a formal model and proof are supplied.
- Gappa/FPTaylor-like tools may bound selected floating-point expressions under
  explicit assumptions.
- Dynamic mixed-tolerance tests, property-based tests, sanitizers, race tools,
  and real integration tests cover the residual gap. Their guarantees remain
  empirical and bounded by coverage.

提出的**渐进验证流水线**必须明确边界：

### 10.1 源码上下文：Clang AST / 源码分析

- 用 Clang AST（必要时结合 Polygeist 等前端）确定性提取声明、循环、类型、
  调用关系、注解、assert 和 source-to-IR provenance。
- SWE 分析可以建议 `noalias`、维度关系等隐含约束，但需绑定源码注解、分配/
  调用点分析、运行时断言或显式人工契约后才可信。
- 运行时断言可在被测执行中证伪假设，但不能普遍证明假设。

### 10.2 循环/访存层：MLIR Affine/Linalg + ISL/Z3

- 从可分析的 affine loop nest 和显式 affine access map 开始。
- 从 IR 推导迭代域和读写访问关系，生成 RAW/WAR/WAW 与边界约束。
- 针对声明的依赖/域性质验证 tiling、interchange、fusion、skewing 和 layout
  变换。
- 若指针别名、非线性索引、不支持控制流、atomic 或同步阻碍 sound lift，应返回
  `UNSUPPORTED` 或缩小切片；不能用猜测约束补空缺。

### 10.3 LLVM 指令层：Alive2 / SMT

- 对受支持的 LLVM IR 变换，按工具的真实语义比较前后片段，包括
  undefined-behavior 约束。
- 记录有界性、支持操作、timeout 和工具版本。Alive2 不是任意整程序或 GPU
  runtime 行为的通用等价证明器。

### 10.4 算法/数值/并发层

- 在具备形式模型和证明时，可用 Lean 建立高层算法引理（例如递推或分块算法）。
- Gappa/FPTaylor 类工具可在显式假设下界定特定浮点表达式误差。
- 动态混合容差测试、property-based 测试、sanitizer、race tool 和真实集成
  测试补足剩余缺口；其保证仍是受覆盖率限制的实证结果。

The **trusted computing base (TCB)** is not “everything that passed.” It is a
versioned set of dependencies whose correctness is assumed or separately
validated for the claimed theorem:

| Layer | Candidate TCB / assumption | Required report |
| --- | --- | --- |
| Source/IR lifting | Clang/Polygeist frontend, build flags, source mapping, importer | Exact version/config, accepted/rejected constructs, lift coverage and provenance |
| IR transformation model | MLIR dialect semantics and rewrite implementation | Dialect/op subset, verifier checks, source-to-IR correspondence |
| Solver/equivalence tools | ISL/Z3/Alive2 and solver configuration | Version, options, result, bounds, timeout, proof/check artifact |
| Compiler/runtime lowering | LLVM/MLIR/CUDA compiler, backend/runtime, driver | Exact version and unproved refinement boundary |
| Harness | immutable evaluator, input generator, timers, reference, scoring | hashes, access policy, test coverage and anti-tampering checks |
| Integration environment | dependencies, ABI, launch/runtime setup | exact environment, tests and remaining assumptions |

The LLM, generated patches, inferred assumptions, profiler interpretations, and
candidate selection are outside the trusted core. However, simply labelling a
solver “TCB” does not make it correct; tool assurance and theorem checking
remain part of the research boundary.

**可信计算基（TCB）**不是“所有通过的东西”，而是为某个声明定理而假定可信
或单独验证的一组版本化依赖：

| 层 | 候选 TCB/假设 | 必须报告 |
| --- | --- | --- |
| 源码/IR 提升 | Clang/Polygeist 前端、build flags、源码映射、importer | 精确版本/配置、接受/拒绝构造、lift 覆盖率和 provenance |
| IR 变换模型 | MLIR dialect 语义及 rewrite 实现 | dialect/op 子集、verifier 检查、source-to-IR 对应 |
| Solver/等价工具 | ISL/Z3/Alive2 与 solver 配置 | 版本、选项、结果、边界、timeout、proof/check 产物 |
| Compiler/runtime lowering | LLVM/MLIR/CUDA compiler、backend/runtime、driver | 精确版本及未证明的 refinement 边界 |
| Harness | 不可变评测器、输入生成、timer、reference、评分逻辑 | hashes、访问策略、测试覆盖和防篡改检查 |
| 集成环境 | dependencies、ABI、launch/runtime 设置 | 精确环境、测试及剩余假设 |

LLM、生成 patch、推断假设、profiler 解读和候选选择都在可信核心之外。但仅
把 solver 标成 TCB 并不会使其自动正确；工具保证和定理检查本身仍是研究边界
的一部分。

The sound statement is **layered assurance**, not “100% proof of optimized
CUDA”:

```text
proof: only the stated property over the encoded model and assumptions
dynamic tests: only exercised inputs/configurations
sanitizers: only covered executions and supported fault classes
benchmark receipt: performance for exact build/device/workload conditions
integration tests: observed compatibility for declared project test surface
```

严谨表述应是**分层保证**，而不是“优化 CUDA 已 100% 证明”：

```text
形式证明：仅覆盖编码模型和假设下声明的性质
动态测试：仅覆盖实际执行的输入/配置
sanitizer：仅覆盖已测试执行与工具支持的故障类别
benchmark receipt：仅说明精确 build/device/workload 条件下的性能
集成测试：仅说明声明项目测试面中观测到的兼容性
```

## 11. Tiered evaluation funnel / 分级评测漏斗

The proposed funnel manages the economic tension between expensive symbolic
checks and cheap screening. Stage thresholds and percentages are empirical
parameters, not promised latencies:

| Tier | Evaluation | Goal | Promotion semantics |
| --- | --- | --- | --- |
| **1: cheap prefilter** | Parse/build, static checks, quick public tests, basic numerical checks | Reject obvious syntax/build/logic failures cheaply | Passing only means “eligible for deeper checks.” |
| **2: symbolic oracle** | Supported MLIR affine dependence/bounds, selected LLVM equivalence/UB checks, property-specific SMT | Produce scoped proof, failure counterexample or explicit unknown | Only the stated properties are proved; unsupported properties remain open. |
| **3: hardware oracle** | Repeated pinned/controlled benchmark, CPU/GPU profiling, applicable sanitizer | Measure utility and physical bottleneck on exact target | A performance result requires valid correctness lane and stable measurement; it does not by itself prove semantics. |
| **4: project promotion and optional RSI** | Hidden/held-out cases, full SWE integration/ABI tests, review, complete receipt; later trajectory curation/training | Establish project relevance and optionally test whether traces improve models | Merge/release and model-training claims require separate human and empirical gates. |

Proposed timings in the source (sub-second Tier 1, seconds-scale Tier 2,
hardware profiling afterward) must be measured on real workloads. Do not encode
them as SLOs before a pilot.

提出的漏斗用于管理昂贵符号检查与廉价筛选之间的成本关系。阶段耗时/比例是
待测参数，不是承诺：

| 层 | 评测 | 目标 | 晋级语义 |
| --- | --- | --- | --- |
| **Tier 1：低成本预筛** | parse/build、静态检查、快速公开测试、基础数值检查 | 低成本拒绝明显语法/build/逻辑错误 | 通过仅意味着“可进入深层检查”。 |
| **Tier 2：符号神谕** | 受支持的 MLIR affine 依赖/边界、选定 LLVM 等价/UB 检查、特定性质 SMT | 产生有范围的证明、失败反例或明确 unknown | 只证明声明性质；unsupported 性质仍未解决。 |
| **Tier 3：硬件神谕** | 重复且受控的 benchmark、CPU/GPU profiling、适用 sanitizer | 在精确目标上测量性能价值与物理瓶颈 | 性能结果要求正确性通道有效且测量稳定；它本身不证明语义。 |
| **Tier 4：项目晋级与可选 RSI** | 隐藏/留出用例、完整 SWE 集成/ABI 测试、review、完整 receipt；后续可整理轨迹训练 | 建立项目相关性，并可选研究轨迹是否改善模型 | 合并/发布和模型训练主张需独立的人审及实验证据。 |

原文提出的耗时（Tier 1 亚秒、Tier 2 秒级、之后硬件 profiling）必须用真实负载
测量；pilot 前不得把它们写成 SLO。

## 12. Research hypotheses / 可证伪假设

### H1 — Counterexample feedback improves sample efficiency

For transformation classes with sound, useful symbolic models, returning a
structured counterexample plus violated property should improve valid-candidate
yield, repair rate, or best verified speedup per fixed search budget relative
to binary pass/fail feedback.

For falsification, fix models, prompts, seeds, task set, token/tool budget and
hardware budget; compare pass/fail versus counterexample feedback; report
solver coverage and counterexample availability. If the verifier rarely emits
actionable counterexamples or gains disappear under equal total cost, H1 is not
supported.

### H2 — Quality-diversity search crosses non-monotonic barriers

MAP-Elites plus a bounded stepping-stone pool should retain useful intermediate
transformations (e.g. layout conversion before vectorization, or legal loop
skewing before tiling) and improve best verified outcome under equal evaluation
budget versus greedy/linear search.

Use tasks known to require multi-step transformations. Measure archive coverage,
stepping-stone descendant success, evaluations to first improvement, and final
verified-fast results. If diversity only stores slower artifacts without
producing successful descendants, H2 is not supported.

### H3 — Hardware diagnostic cards improve transformation selection

Structured profiler/compiler feedback should outperform total runtime alone in
choosing transformations relevant to the bottleneck, after controlling for
extra profiling cost and noise.

### H4 — Progressive verification improves total search throughput

Cheap prefilters followed by scope-appropriate symbolic/hardware checks should
improve verified candidate yield per unit wall-clock/tool cost relative to
running the most expensive checks on every candidate, without changing final
correctness criteria.

### H5 — SWE semantic anchoring improves real-project transfer

Source/call-site/contract slices and integration gates should improve the rate
at which kernel-level wins remain valid and beneficial in the parent project,
compared with optimizing isolated kernels alone.

### H6 — Verified trajectories may support model-level RSI (high-risk)

Search trajectories `(parent, diagnostic card, counterexample history,
transformation, proof scope, measured outcome)` may be curated into SFT or
preference/RL data. This is a later hypothesis: test against equal-data,
equal-compute baselines on held-out operators, devices and repositories. Do not
assume synthetic trajectories are “zero hallucination,” and do not describe
search-time optimization as weight-level RSI before model weights are actually
updated and generalization is measured.

### H1 — 反例反馈提升样本效率

对具有 sound 且有用符号模型的变换类型，返回结构化 counterexample 和被违反
性质，相比单纯 pass/fail，应提高有效候选比例、修复率，或固定搜索预算内的
best verified speedup。

证伪设计：固定模型、prompt、seed、任务集、token/tool 与硬件预算；对比
pass/fail 和 counterexample 反馈；报告 verifier 覆盖率与可用反例比例。若验证器
很少产生可行动反例，或等总成本后收益消失，则 H1 不成立。

### H2 — 质量—多样性搜索跨越非单调障碍

MAP-Elites 与有界 stepping-stone 池应保留有用的中间变换（例如先转 layout 再
vectorize，或先合法 skew 再 tiling），并在相同评测预算下优于 greedy/linear
search。

使用已知需要多步变换的任务，测量 archive 覆盖、stepping-stone 后代成功率、
首次提升所需评测次数和最终 verified-fast 结果。若多样性只保存较慢产物而无
成功后代，则 H2 不成立。

### H3 — 硬件诊断卡改善变换选择

在控制额外 profiling 成本与噪声后，结构化 profiler/compiler 反馈应比只给总
运行时间更有助于选择与瓶颈相关的变换。

### H4 — 渐进验证提高总搜索吞吐

先低成本预筛，再执行范围匹配的符号/硬件检查，在不改变最终正确性标准的前提
下，应比每个候选都跑最昂贵检查提高单位 wall-clock/tool cost 的 verified
candidate yield。

### H5 — SWE 语义锚定改善真实项目迁移

源码/调用点/契约切片和集成门禁，相比只优化孤立 kernel，应提高 kernel 局部
性能提升在上游项目中仍有效且有益的比例。

### H6 — Verified trajectories 可能支持模型级 RSI（高风险）

搜索轨迹 `(parent, diagnostic card, counterexample history, transformation,
proof scope, measured outcome)` 可整理为 SFT 或 preference/RL 数据。这是后续
假设：需在留出的 operator、设备和仓库上，与等数据量/等计算量 baseline 对比。
不能预设合成轨迹“零幻觉”，也不能在模型权重未实际更新并测量泛化前，把
search-time optimization 称为 weight-level RSI。

## 13. Experimental plan / 实验设计

### 13.1 Benchmark layers

1. **Microkernel and loop layer**
   - PolyBench/C-style affine loops for dependence, tiling, interchange,
     skewing, vectorization and non-monotonic stepping stones.
   - GPU kernel tasks such as KernelBench-like workloads for generated or
     transformed operator variants.
2. **RouteInfra-native layer**
   - Existing RouteIR operators and `KernelAutotuner`, then FusionInfer
     prefill/decode, batching, KV and scheduler paths.
   - Begin with CPU/local fixtures and available devices; only advertise
     device-specific evidence that was actually run.
3. **Real repository SWE-performance layer**
   - Curated, revision-pinned hotspots from projects such as llama.cpp,
     OpenFOAM, Eigen or other suitable HPC/AI repositories.
   - Each task needs a reproducible build, public/hidden test split, hotspot
     evidence, integration contract, license review and upstream-compatible
     patch boundary.

### 13.2 Baselines

- Compiler defaults and tuned flags: e.g. GCC/Clang/NVCC `-O3` with the exact
  platform-appropriate settings.
- Existing auto-tuners/compiler systems where applicable: LLVM Polly,
  TVM/Ansor, and platform-native autotuning.
- LLM baselines under equal budgets: linear ReAct, Best-of-N, greedy
  best-so-far evolution, and profiler-only search.
- Symbolic ablations: pass/fail only, no counterexample; no symbolic oracle;
  restricted proof coverage.
- Archive ablations: no MAP-Elites, no UCB selection, no stepping-stone pool.
- Funnel ablations: full expensive evaluation per candidate versus staged
  evaluation.
- For named external research systems, use public implementations/protocols
  only where reproducible and licensing permits; do not claim to reproduce a
  system from a high-level description alone.

### 13.3 Metrics

- **Verified-fast_p**: fraction of tasks with an eligible scoped proof/assurance
  result, required integration checks, and speedup ≥ `p` under matched
  conditions. Report formal-proof-backed and empirical-only lanes separately.
- Best speedup and geometric mean across tasks; regressions and task completion
  rate.
- Candidate validity, verifier coverage, `UNKNOWN/TIMEOUT/UNSUPPORTED` rate,
  counterexample yield and usefulness.
- **CEGIS repair rate**: fraction of counterexample-receiving candidates
  repaired within a declared number of attempts, e.g. three.
- **Reward-hacking detection rate**: planted/adversarial invalid candidates
  caught by each evaluator layer; do not call this elimination.
- Wall-clock, model tokens/calls, CPU/GPU-hours, tool cost, symbolic-check
  share, profiling overhead and energy when measurable.
- Archive niche coverage, unique transformation families, stepping-stone
  descendants and diversity-conditioned improvement.
- Performance distribution, median/p95, CV, confidence intervals and
  measurement invalidation/retry rate.
- SWE integration pass rate, ABI/API regressions, hidden test performance and
  patch review burden.

### 13.4 Ablations

At fixed total token, wall-clock, and hardware budgets, compare:

1. **w/o symbolic counterexamples**: verifier returns only pass/fail.
2. **w/o symbolic oracle**: test-driven search only.
3. **w/o MAP-Elites and stepping-stone pool**: greedy/linear archive.
4. **w/o hardware profiler card**: total elapsed time only.
5. **w/o tiered funnel**: run full expensive evaluation on every candidate.
6. **w/o SWE context/integration**: optimize isolated function only.
7. Optional **w/o negative memory** and **w/o UCB** to isolate archive
   components.

### 13.5 TTC scaling and economic accounting

- Sweep search budgets from roughly `10^1` to `10^3` candidate evaluations
  where feasible; plot best verified-fast_p, valid candidate yield, and
  compute/tool cost.
- Compare whether pure test-driven search plateaus or overfits versus whether
  dual-oracle search improves under equal budgets. Treat “scaling collapse and
  restoration” as a hypothesis to establish, not a foregone conclusion.
- Attribute cost to LLM generation, compile/build, tests, symbolic checks,
  hardware profiling, integration, and human review.
- Measure whether stage ordering maximizes verified results per unit cost, and
  where the funnel saturates.
- Run paired seeds/tasks and publish negative results, not only the best run.

## 13. 实验计划

### 13.1 多层基准

1. **微内核与循环层**
   - PolyBench/C 风格 affine loops，覆盖 dependence、tiling、interchange、
     skewing、vectorization 和非单调 stepping stone。
   - 类 KernelBench GPU workload，评估生成或变换的算子变体。
2. **RouteInfra 原生层**
   - 现有 RouteIR operators 与 `KernelAutotuner`，再扩展到 FusionInfer
     prefill/decode、batching、KV 和 scheduler 路径。
   - 从 CPU/local fixture 和实际可用设备开始；只宣传真实运行过的设备证据。
3. **真实仓库 SWE-performance 层**
   - 从 llama.cpp、OpenFOAM、Eigen 或其他适用 HPC/AI 仓库整理固定 revision
     的热点。
   - 每个任务需有可复现 build、公开/隐藏测试划分、hotspot 证据、集成契约、
     license review 和兼容上游的 patch 边界。

### 13.2 对照基线

- 编译器默认与调优 flags：例如 GCC/Clang/NVCC `-O3` 及平台精确配置。
- 适用时比较现有 autotuner/compiler：LLVM Polly、TVM/Ansor 和平台原生调优。
- 等预算 LLM baseline：线性 ReAct、Best-of-N、greedy best-so-far evolution、
  profiler-only search。
- 符号消融：只有 pass/fail、不返回反例；完全无符号神谕；受限证明覆盖。
- 档案消融：无 MAP-Elites、无 UCB、无 stepping-stone 池。
- Funnel 消融：每个候选完整昂贵评测 vs 分阶段评测。
- 对具名外部研究系统，仅在公开实现/协议可复现且许可证允许时比较；不能凭
  高层描述宣称已复现。

### 13.3 指标

- **Verified-fast_p**：满足适用范围证明/保证结果、必需集成检查，且匹配条件下
  speedup ≥ `p` 的任务比例。形式证明支持与纯实证通道分别报告。
- 各任务 best speedup、几何平均、回归和任务完成率。
- 候选有效率、verifier 覆盖率、`UNKNOWN/TIMEOUT/UNSUPPORTED` 比率、
  counterexample 产出率与可用性。
- **CEGIS repair rate**：收到 counterexample 的候选在声明尝试次数（例如 3 次）
  内修复的比例。
- **Reward-hacking detection rate**：每层 evaluator 捕获植入/对抗无效候选的比例；
  不称作彻底消除。
- wall-clock、模型 token/call、CPU/GPU-hours、工具成本、符号检查成本占比、
  profiling overhead，以及可测量时的 energy。
- archive niche 覆盖、变换家族数量、stepping-stone 后代及按多样性分组的提升。
- 性能分布、median/p95、CV、置信区间与测量无效/重试率。
- SWE 集成通过率、ABI/API 回归、隐藏集表现和 patch review 成本。

### 13.4 消融实验

固定总 token、wall-clock、硬件预算，对比：

1. **去除符号反例**：验证器只返回 pass/fail。
2. **去除符号神谕**：纯测试驱动搜索。
3. **去除 MAP-Elites 和 stepping-stone 池**：退化为 greedy/linear archive。
4. **去除硬件 profiler 卡**：只给总 elapsed time。
5. **去除分级 funnel**：每个候选都运行完整昂贵评测。
6. **去除 SWE 上下文/集成**：只优化孤立函数。
7. 可选 **去除 negative memory**、**去除 UCB**，隔离档案子组件。

### 13.5 TTC 扩展与成本核算

- 在可行范围内将搜索预算从约 `10^1` 扫到 `10^3` 次候选评测，绘制
  best verified-fast_p、有效候选率和计算/工具成本。
- 在相同预算下检查纯测试驱动搜索是否停滞/过拟合，以及双神谕搜索是否改善。
  “scaling 坍塌与恢复”是待证假设，不是预设结论。
- 把成本拆分到 LLM 生成、compile/build、tests、符号检查、硬件 profiling、
  integration 和人工 review。
- 测量阶段排序是否最大化单位成本的 verified 结果，以及 funnel 在何处饱和。
- 使用成对 seed/task，并发布负结果，不只发布最好一次。

## 14. Reviewer critique and research sharpening / 审稿人视角与研究收敛

The attachment's self-critique is important and should remain visible. A
reviewer could reasonably reject an early version for:

1. **System soup / unclear singular contribution.** SWE, Lean, Z3, Alive2,
   MLIR, CUDA, MAP-Elites, UCB and RSI can look like a tool collage. The paper
   must identify one causal claim—most plausibly the value of dual-oracle
   structured feedback for TTC search under non-monotonic optimization—and
   make other modules enabling machinery or ablations.
2. **Auto-lifting overclaim.** Arbitrary C++/CUDA lifting is not a credible
   assumption. Bound the first domain to analyzable IR constructs and publish
   accepted/rejected coverage.
3. **Spec/TCB gap.** A solver can prove a weak or mismatched spec. Track
   assumptions, validate source correspondence and measure false assurance.
4. **Refinement gap.** IR equivalence does not automatically imply deployed
   binary equivalence. Explicitly show which lowering edges are trusted,
   tested, or unverified.
5. **Formal-oracle coverage and cost.** If most candidates are unsupported or
   time out, the proposed feedback may not scale. Report coverage and cost
   before claiming benefit.
6. **No learning contribution.** Inference-time search alone may be seen as
   prompt engineering plus tools. A rigorous TTC scaling result could stand on
   its own; weight-level RSI is a separate later experiment with controlled
   training baselines.
7. **Novelty and baseline burden.** Compare fairly against compiler autotuning,
   best-of-N, test-driven agents and quality-diversity search—not only weak
   linear ReAct.
8. **Overclaiming reward hacking.** A finite test suite and scoped proof
   cannot eliminate all evaluator exploitation. Use threat models, planted
   attacks and measured detection rates.

The strongest path is not “add every component to RouteInfra.” It is:

```text
one sharply defined transformation family
  -> sound, measurable symbolic feedback
  -> matched-budget search comparison
  -> demonstrated non-monotonic tasks
  -> RouteInfra-native and real-project validation
  -> broaden scope only when coverage/cost evidence supports it
```

附件中的自我批评应保留。审稿人可能基于以下问题合理拒稿：

1. **系统大杂烩/核心贡献不清。** SWE、Lean、Z3、Alive2、MLIR、CUDA、
   MAP-Elites、UCB 和 RSI 看起来像工具拼盘。论文必须提出一个因果性主张——
   最可能是双神谕结构反馈对非单调优化 TTC 搜索的价值；其他模块要么是使能
   机制，要么作为消融。
2. **Auto-lifting 过度承诺。** 任意 C++/CUDA 提升不可信。首版范围应限定为
   可分析 IR 构造，并公开 accepted/rejected coverage。
3. **Spec/TCB 缺口。** Solver 可能证明了过弱或不匹配的规约。必须追踪假设、
   校验源码对应，并测量错误保证风险。
4. **Refinement gap。** IR 等价不自动意味着部署 binary 等价。要明确展示哪些
   lowering 边被信任、测试或仍未验证。
5. **符号神谕覆盖率与成本。** 若大多数候选 unsupported 或 timeout，反馈方法
   可能无法扩展。主张收益前必须报告覆盖与成本。
6. **缺少学习贡献。** 仅 inference-time search 可能被看作 prompt engineering +
   tools。严谨 TTC scaling 结果可独立成立；权重级 RSI 是后续独立实验，需控制
   训练基线。
7. **新颖性与基线负担。** 需公平对比 compiler autotuning、best-of-N、
   test-driven agent 和质量—多样性搜索，不能只对比弱的线性 ReAct。
8. **Reward hacking 过度承诺。** 有限测试和范围化证明不能消除所有评测器利用。
   应定义 threat model、植入攻击并测量捕获率。

最强路线不是“把所有组件塞进 RouteInfra”，而是：

```text
一个边界清晰的变换家族
  -> sound 且可测量的符号反馈
  -> 等预算搜索对照
  -> 展示非单调任务
  -> RouteInfra 原生与真实项目验证
  -> 覆盖率/成本证据支持后再扩展范围
```

The aspiration to reach ICLR/ICML/NeurIPS oral-level impact should be treated
as a bar, not a promised outcome. The research must first demonstrate a
surprising, replicated scaling result and isolate its cause. “Verified
trajectories” may later support SFT/RL (including GRPO-style experiments), but
must be compared at equal data/compute and tested for held-out hardware,
operators, and repositories. A purported self-improvement loop that only
replays its own benchmark distribution is not evidence of general RSI.

冲击 ICLR/ICML/NeurIPS oral 级别应作为研究标准，而不是结果承诺。首先要展示
可复现的非预期 scaling 现象并隔离其因果。Verified trajectories 未来可用于
SFT/RL（包括 GRPO 类实验），但必须等数据/算力对照，并在留出的硬件、operator
和仓库上检验。只在自身 benchmark 分布上循环训练，不构成通用 RSI 证据。

## 15. RouteInfra integration roadmap / RouteInfra 融合路线图

This track runs alongside the Program OS and inference-substrate tracks. It
reuses their receipts and device/composition facts; it does not replace them.
The Track C stages below are gates, not calendar-based promises.

本研究线与 Program OS、推理基础设施并行推进，复用它们的 receipts、设备和组合
事实，不替代原方向。Track C 阶段是验收门，不是日期承诺。

### C0 — Research contract and truthful baseline

- Inventory the current RouteIR, kernel autotune, benchmark, evidence, device,
  composition and FusionInfer surfaces; freeze interfaces to reuse.
- Define candidate identity, verifier outcomes/scope, diagnostic-card schema,
  trial receipt, objective, provenance and failure codes.
- Select one initial CPU- or GPU-supported transformation class based on
  available hardware/tooling and existing RouteInfra code—not on assumed
  universal coverage.
- Capture unmodified baseline outputs, tests, runtime distribution, profiler
  availability and costs.

**Gate:** deterministic contract tests; no generated patch execution; all
metrics carry provenance; unsupported/unknown is fail-closed for proof claims.

### C1 — Search and archive core

- Implement Profile-Guided ReAct orchestration behind a model-provider
  interface; no model/vendor client is mandatory.
- Implement immutable candidate lineage, MAP-Elites niches, UCB-style
  selection, negative memory, bounded stepping-stone incubation and budget
  accounting.
- Add diagnostic cards and trial receipts, with serialization and replay.
- Evaluate with deterministic fake or toy oracles for contract behavior only;
  label these tests as contract/local.

**Gate:** seeds replay the same parent-selection trajectory; rejected
candidates cannot enter the verified archive; noisy fitness is not treated as
certain.

### C2 — One real harness adapter

- Reuse benchmark provenance and device discovery for one environment.
- Implement isolated build/test/benchmark execution with allowlisted patch
  regions, timeout/resource limits and immutable evaluator digests.
- Parse one real profiler/compiler report into a typed card; preserve raw report
  artifact.
- Run actual hardware measurements where the local machine supports them.

**Gate:** reproducible receipt with exact source/build/tool/device, warmup,
repetitions, variance, correctness reference and negative-path records. No
performance claim from mocks.

### C3 — First symbolic bridge

- Start with a small affine loop/access subset represented in MLIR or an
  equivalent explicit iteration/access model.
- Generate dependence/bounds obligations and counterexamples for one
  transformation family (e.g. tiling/interchange).
- Keep a manual, reviewed source-to-model contract initially; automate lifting
  incrementally and measure coverage.
- Integrate a solver adapter with explicit `PASS/FAIL/UNKNOWN/TIMEOUT/
  UNSUPPORTED` outputs and scope digests.

**Gate:** positive and negative fixtures, known counterexamples, solver
timeout/unknown tests, and independent review that the theorem matches the
encoded property. No broad CUDA-equivalence claim.

### C4 — Dual-oracle controlled experiment

- Compare binary feedback, symbolic counterexample feedback, profiler-only,
  MAP-Elites/stepping-stone and combined policies under equal budgets.
- Use tasks with known non-monotonic paths and multiple seeds.
- Quantify proof coverage, cost, counterexample usefulness, valid speedup and
  search scaling.

**Gate:** preregistered hypotheses and exclusions; publish null/negative
results; no claim of scaling restoration without replicated curves.

### C5 — RouteInfra end-to-end integration

- Apply the method to RouteInfra RouteIR/native kernel/FusionInfer targets.
- Preserve old benchmark schema and emit additive optimization receipts.
- Run parent-project correctness, compatibility, integration and release gates.
- Bind results to the same device/composition evidence used by RouteInfra
  routing.

**Gate:** exact end-to-end receipt for each advertised target; local microkernel
success cannot imply inference or workflow-level improvement.

### C6 — SWE repository transfer

- Add source slicing, call-graph/AST context, patch-region restrictions,
  source-to-IR provenance, ABI checks and real project test harnesses.
- Evaluate on revision-pinned external and RouteInfra repositories under
  reviewed licenses.
- Measure how often local verified speedups survive project integration.

**Gate:** held-out repositories/tasks, reproducible integration results,
security/license review and human review before upstream patch/merge.

### C7 — Optional verified-trajectory learning

- Curate receipts and trajectories with proof scope, failures and uncertainty;
  remove secrets/private source and enforce licenses.
- Train SFT/preference/RL variants only after a stable search baseline exists.
- Compare equal data, model, training and inference budgets on held-out
  operators/devices/projects.

**Gate:** demonstrated generalization beyond trajectory-generation tasks;
otherwise retain as future work and do not call it RSI.

### C0 — 研究契约与真实基线

- 清点并冻结要复用的 RouteIR、kernel autotune、benchmark、evidence、device、
  composition 和 FusionInfer 接口。
- 定义候选身份、验证结果/范围、诊断卡 schema、trial receipt、目标函数、
  provenance 与 failure codes。
- 根据本地可用硬件/工具及 RouteInfra 已有代码，选择首个 CPU 或 GPU 变换类型，
  不假设普遍覆盖。
- 记录未修改基线的输出、测试、运行时间分布、profiler 可用性和成本。

**门禁：**确定性契约测试；不执行生成 patch；所有指标带来源；对证明主张，
unsupported/unknown 必须 fail-closed。

### C1 — 搜索与档案核心

- 在 model-provider 接口后实现 Profile-Guided ReAct 编排，不强制依赖特定模型/
  厂商客户端。
- 实现不可变候选 lineage、MAP-Elites niche、UCB 类选择、失败记忆、有界
  stepping-stone 孵化和预算核算。
- 添加诊断卡与 trial receipt 序列化/回放。
- 用确定性 fake/toy oracle 只验证契约行为；明确标记为 contract/local。

**门禁：**相同 seed 可回放相同父节点选择轨迹；拒绝候选不可进入 verified
archive；不能把噪声 fitness 当确定值。

### C2 — 一个真实 Harness adapter

- 在一个环境中复用 benchmark provenance 和设备发现。
- 实现隔离 build/test/benchmark、patch allowlist、timeout/resource limit 和
   immutable evaluator digest。
- 将一种真实 profiler/compiler 报告解析为 typed card，同时保留原始产物。
- 本机支持时实跑真实硬件测量。

**门禁：**receipt 绑定精确 source/build/tool/device、warmup、重复次数、方差、
correctness reference 和负路径。不能从 mock 推性能结论。

### C3 — 首个符号桥梁

- 从 MLIR 或等效显式迭代/访存模型中的小型 affine loop 子集开始。
- 针对一种变换家族（如 tiling/interchange）生成 dependence/bounds 义务和反例。
- 初期保留人工审查的 source-to-model 契约，逐步自动提升并测量覆盖率。
- 集成有明确 `PASS/FAIL/UNKNOWN/TIMEOUT/UNSUPPORTED` 输出和 scope digest 的
  solver adapter。

**门禁：**正/负 fixture、已知 counterexample、solver timeout/unknown 测试，以及
独立审查定理是否对应所编码性质。不得泛称 CUDA 等价证明。

### C4 — 双神谕受控实验

- 在等预算下比较 binary feedback、symbolic counterexample feedback、
  profiler-only、MAP-Elites/stepping-stone 和组合策略。
- 使用已知存在非单调路径的任务和多 seed。
- 量化 proof coverage、成本、反例有用性、有效 speedup 和 search scaling。

**门禁：**预注册假设/排除条件；发布无效/负结果；未经重复曲线不宣称恢复 scaling。

### C5 — RouteInfra 端到端融合

- 将方法应用于 RouteInfra RouteIR/native kernel/FusionInfer 目标。
- 保留旧 benchmark schema，新增兼容的 optimization receipts。
- 运行主项目 correctness、兼容性、集成与 release 门禁。
- 将结果绑定到 RouteInfra 路由使用的同一设备/组合证据。

**门禁：**每个宣传目标都有精确端到端 receipt；局部 microkernel 成功不能推导
推理/工作流层改善。

### C6 — SWE 仓库迁移

- 加入源码切片、call graph/AST 上下文、patch region 限制、source-to-IR
  provenance、ABI 检查和真实项目 harness。
- 在许可证审查后的固定 revision 外部/RouteInfra 仓库评估。
- 测量局部 verified speedup 有多少能在项目集成中保留。

**门禁：**留出仓库/任务、可复现集成结果、安全/许可证审查，以及上游 patch/
merge 前的人审。

### C7 — 可选 verified-trajectory learning

- 整理包含 proof scope、失败和不确定度的 receipts/轨迹；去除秘密/隐私源码并
  检查许可证。
- 只有稳定搜索 baseline 建立后才训练 SFT/preference/RL 变体。
- 在留出 operator/设备/项目上，以相同数据、模型、训练和推理预算对照。

**门禁：**证明对轨迹生成任务之外的泛化；否则保留为 future work，不称作 RSI。

## 16. Compatibility with the Program OS vision / 与 Program OS 愿景的兼容

The two research lines share RouteInfra's evidence substrate but optimize
different objects:

| Track | Primary object | Question |
| --- | --- | --- |
| Program OS / continuation placement | `ProgramContinuation` plus state, authority and next phase | Where should the next phase and its state live and execute? |
| Dual-oracle performance evolution | `CandidateArtifact` plus semantic contract and hardware evidence | Which code/IR transformation is legal and faster on this target? |
| Shared RouteInfra substrate | device/composition/evidence receipts, RouteIR, benchmark provenance, plugins | What exact components, machine, build, runtime and evidence support the decision? |

They connect when a program phase selects an optimized RouteIR execution
profile: the continuation planner chooses among only those profiles whose
correctness scope and hardware receipt match the live composition and device.
Conversely, workload receipts can expose optimization targets, but workflow
performance cannot be inferred from kernel speed alone.

两条研究线共享 RouteInfra evidence 底座，但优化对象不同：

| 研究线 | 主对象 | 研究问题 |
| --- | --- | --- |
| Program OS / continuation placement | `ProgramContinuation` 加状态、权限与下一阶段 | 下一阶段及其状态应放在哪里执行？ |
| 双神谕性能进化 | `CandidateArtifact` 加语义契约与硬件证据 | 哪种代码/IR 变换在目标上语义合法且更快？ |
| 共享 RouteInfra 底座 | device/composition/evidence receipts、RouteIR、benchmark provenance、plugins | 哪些精确组件、机器、build、runtime 和证据支持决策？ |

当程序阶段选择优化后的 RouteIR execution profile 时，两条线衔接：continuation
planner 只能从正确性范围和硬件 receipt 与当前组合/设备相符的 profile 中选择。
反过来，workflow receipts 可暴露优化目标，但 kernel 变快不能单独推出工作流
变快。

## 17. Explicit non-claims / 明确不作的主张

- RouteInfra does not yet provide a general LLM-driven HPC coding agent by virtue
  of having RouteIR or a kernel autotuner.
- A passing SMT/Alive2 result is not automatically a proof of whole-program,
  floating-point, CUDA runtime, data-race, or deployed-binary correctness.
- A solver `UNKNOWN`, timeout, unsupported feature, missing counter, or failed
  lift is never a pass.
- A benchmark speedup is valid only for the exact candidate, baseline,
  workload, build, device, runtime and measurement protocol in its receipt.
- A locally faster kernel may regress end-to-end inference due to launch,
  batching, memory, KV, scheduling, or workflow effects.
- MAP-Elites/UCB/stepping-stone thresholds are hypotheses to evaluate, not
  universal optima.
- Test-time search does not equal recursive model self-improvement. RSI requires
  an actual learning loop and held-out generalization evidence.
- No component should be called production-ready based on import checks, mock
  oracles, synthetic graphs or design documents.

- RouteInfra 不会因为已有 RouteIR 或 kernel autotuner 就自动成为通用 LLM HPC
  coding agent。
- SMT/Alive2 通过不自动证明整程序、浮点、CUDA runtime、data race 或部署
  binary 正确。
- Solver `UNKNOWN`、timeout、unsupported feature、缺计数器或 lift 失败绝不是 pass。
- Benchmark speedup 只对 receipt 中精确候选、基线、负载、build、设备、runtime
  和测量协议有效。
- 局部 kernel 变快仍可能因 launch、batching、memory、KV、调度或 workflow
  效应导致端到端推理退化。
- MAP-Elites/UCB/stepping-stone 阈值是待评估假设，不是普遍最优。
- 测试时搜索不等于模型递归自我改进。RSI 需要真实学习环和留出泛化证据。
- 不能基于 import check、mock oracle、synthetic graph 或设计文档称组件已生产就绪。

## 18. Source material / 来源材料

This proposal is based on the user-supplied research document:

- `chatgpt-export_11_26 00_21 LLM+ReAct优化超算代码.md`

It is integrated with RouteInfra's existing project direction:

- [`PROGRAM_OS_VISION.md`](PROGRAM_OS_VISION.md)
- [`ROADMAP.md`](../ROADMAP.md)

The research names and benchmark/tool references inherited from the supplied
document are proposed comparison points, not independently audited literature
claims. Before publication, pin papers, versions, licenses and reproducible
implementations in a separate related-work audit.

本文基于用户提供的研究材料：

- `chatgpt-export_11_26 00_21 LLM+ReAct优化超算代码.md`

并与 RouteInfra 既有项目方向衔接：

- [`PROGRAM_OS_VISION.md`](PROGRAM_OS_VISION.md)
- [`ROADMAP.md`](../ROADMAP.md)

继承自用户材料的研究名称、benchmark/tool 引用是拟议对比点，不代表已经独立
审计过相关文献。正式发表前，应另行核实论文、版本、许可证和可复现实现。
