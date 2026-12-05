# RouteInfra Program OS Vision / LLM 程序分布式操作系统愿景

> Status: design proposal. This document defines a target architecture and
> evidence gates; it is not a production-readiness claim.
>
> 状态：设计提案。本文定义目标架构和证据门禁，不代表相关能力已经生产就绪。

## 1. Mother insight / 母 insight

Today's frontier inference framework increasingly looks less like a faster
`model.generate()` implementation and more like a **distributed operating
system built for LLM programs**.

今天所谓最前沿的 inference framework，越来越不像一个
`model.generate()` 的高性能实现，反而越来越像一个为 **LLM programs**
专门设计的分布式操作系统。

This conclusion is reached from two independent directions:

- `von.md` starts from the program: an LLM is the execution unit, context and
  memory are a hierarchy, tools are devices/syscalls, human input is an
  interrupt, multi-agent work is concurrency, and sandbox/capabilities are the
  protection boundary.
- Modern inference infrastructure starts from the machine: KV becomes
  distributed state, prefill/decode becomes an online placement choice,
  network and topology become scheduling inputs, and an Agent workflow outlives
  any one request.

`von.md` 是从 Agent/程序语义自顶向下推到 OS；推理 infra 的演进则从
GPU、KV、P/D、网络与调度自底向上推到分布式状态系统。两条路径在同一个
架构对象上汇合：

> **RouteInfra is an evidence-gated distributed operating system for stateful
> LLM programs.**
>
> **RouteInfra 是面向有状态 LLM 程序、由可复现实机证据约束的分布式执行内核。**

这不是把 OS 术语贴到 Agent 上，而是把类比落实为可序列化契约、调度对象、
一致性边界、故障语义和可证伪实验。

## 2. The core research object / 核心研究对象

The central scheduling object is no longer only a `RouteRequest`. It is a
durable **program continuation**: the next executable phase of a workflow,
together with the state, authority, causal history, and recovery information
required to resume it safely.

核心调度对象不再只是一次 `RouteRequest`，而是可持久化的
**ProgramContinuation（程序续体）**：工作流下一段可执行阶段，以及安全恢复
它所需的状态、权限、因果历史和故障恢复信息。

This produces a sharper research problem than “workflow-aware routing”:

> **Continuation Placement** — at every safe phase boundary, jointly place the
> next computation and the state required to resume it.
>
> **续体放置**——在每个安全阶段边界，联合决定下一段计算及其可恢复状态
> 放在哪里、由什么组合执行。

The existing RouteInfra joint plan:

```text
model -> variant -> execution profile -> operators -> engine -> backend -> device
```

becomes:

```text
program phase
  -> continuation and authority
  -> model / model variant
  -> ProgramIR-to-RouteIR boundary
  -> execution composition
  -> compute placement
  -> state placement / movement / retention
  -> checkpoint and recovery policy
  -> device / NUMA / NIC / node
```

## 3. Why request-level scheduling is insufficient / 为什么 request 不再够用

An agent workload has temporal structure:

```text
think -> tool call -> wait -> resume -> verify -> commit
```

相邻推理请求不是独立事件。工具等待期间，运行时往往已知同一模型、prefix、
KV lineage、sandbox、检索页或 capability 即将再次使用。Request-only scheduler
看到的是“当前没有 GPU 请求”；program-aware scheduler 看到的是“一个带未来
依赖的挂起进程”。

因此，系统真正要消除的不是单一 GPU 利用率不足，而是：

> **计算位置与状态位置的错位。**

KV、上下文页、RAG 结果、模型权重、容器镜像、工具 future 和安全能力可能
分别位于不同节点。只优化 token 生成，会把代价转移为冷加载、KV 搬运、恢复
重算、网络等待和副作用回滚。

## 4. New insights / 新 insight

### 4.1 Continuation is the scheduling unit / 续体才是调度单元

`RouteRequest` remains the compatibility unit for one inference call.
`ProgramContinuation` becomes the durable unit across calls.

A continuation contains typed, policy-governed state. RouteInfra must not depend
on persisting hidden chain-of-thought. By default, receipts retain digests,
typed state references, route features, and decisions—not raw prompts or
private reasoning. If a deployment persists conversation content for resume,
that uses an explicit encryption and retention policy separate from receipts.

### 4.2 State-motion bottleneck / 状态搬运瓶颈

The next bottleneck is not FLOPs alone. It is **state movement amplification**:
how much model, KV, context, retrieval, sandbox, and recovery state is moved or
recomputed for each useful committed unit of work.

| Metric | Definition | Why it matters |
| --- | --- | --- |
| State Movement Amplification | moved state bytes / committed useful output token | Exposes compute wins that flood the network. |
| Resume Latency | ready event -> first resumed token or action | Measures tool-wait and checkpoint quality. |
| Recovery Amplification | replayed or recomputed tokens / committed tokens | Quantifies recovery waste. |
| Workflow Goodput | SLO-compliant completed workflows / time | Prevents request throughput from hiding workflow stalls. |
| Speculation Waste | discarded prefetch/draft/branch work / issued work | Governs safe speculation. |
| State Locality Hit Rate | resumed phases finding required state local | Connects KV, model, sandbox, and context locality. |

### 4.3 Semantic DMA / 语义 DMA

When an LLM waits for a tool, the system should not merely release a GPU. It can
move **reversible, read-only state** without waking the model executor:

- prefetch the likely next model or adapter;
- move compatible KV to a candidate resume node;
- fetch context/RAG pages into an allowed memory tier;
- warm a sandbox or connector;
- stage a tool result when its future becomes ready.

This is “semantic DMA”: program semantics identify likely successor phases,
while the data plane moves state asynchronously. Successor prediction starts in
shadow mode. An irreversible side effect is never speculatively executed merely
because a branch is likely.

### 4.4 Phase-elastic execution / 阶段弹性执行

Prefill/decode disaggregation is one instance of a broader choice. At a safe
boundary, the planner may choose:

```text
colocate | disaggregate | migrate | hibernate | replicate | recompute
```

The choice depends on queue depth, model residency, KV lineage, tool ETA,
network congestion, memory pressure, topology, deadline, energy, and recovery
risk. No kernel, scheduler, engine, or KV layout is switched at an arbitrary
token boundary.

### 4.5 State residency rights / 状态驻留权

Layout compatibility is necessary but insufficient. Every state object needs a
policy describing whether a continuation may:

```text
read | keep | move | replicate | share | evict | transform | commit
```

The policy is bound to tenant, workflow, model identity, state lineage,
retention, security domain, and execution plan. A valid KV fingerprint does not
grant cross-tenant reuse; a valid tool result does not grant permission to
commit a side effect.

### 4.6 Program-level receipts / 程序级 Receipt

Component and composition receipts prove only their own scope. They cannot
prove that a workflow resumed from the right state, preserved causal order, or
committed an action safely.

`ContinuationReceipt` and `WorkflowReceipt` record:

- safe-point and phase transitions;
- state lineage and residency decisions;
- component/composition receipt IDs;
- tool future readiness and timeout;
- checkpoint, resume, migration, replay, and recovery events;
- capability and side-effect decisions;
- every hard-gate rejection;
- end-to-end workflow SLO outcome.

Receipts are privacy-safe audit artifacts, not raw reasoning transcripts.

### 4.7 Two IRs, one online kernel / 两层 IR，一个在线内核

RouteInfra should not overload RouteIR with workflow semantics.

- **ProgramIR** describes phases, control flow, typed state, tool futures,
  capabilities, side effects, idempotency, compensation, and safe points.
- **RouteIR** describes one model execution graph: operators, tensors, symbolic
  shapes, KV state, collectives, layout, placement, and lowering.

ProgramIR answers “what may execute next and with what effects?” RouteIR answers
“how should this model phase execute on this hardware?” The online planner joins
them at a continuation safe point.

This preserves FusionInfer and the current RouteIR research path while enabling
workflow-level scheduling without turning the model compiler into an Agent
orchestrator.

### 4.8 The Continuation ABI is the ecosystem boundary / 续体 ABI 是生态边界

The most important open-source artifact is not one scheduler heuristic. It is a
stable **Continuation ABI** made from `ProgramContinuation`, `StateHandle`,
`ContinuationPlan`, and `ContinuationReceipt`.

- Agent frameworks describe phase, dependency, effect, and recovery intent
  without importing vLLM, SGLang, LMCache, or Mooncake internals.
- Engines and state providers expose capabilities and receipts without knowing
  LangGraph/AutoGen application graphs.
- The RouteInfra kernel is the only layer that joins live program intent with
  live infrastructure evidence.

This plays the role that syscall/VFS/driver ABIs play in a conventional OS: it
allows both sides to evolve independently while keeping authority, failure, and
evidence semantics explicit.

### 4.9 Semantic hints are not authority / 语义提示不等于执行权限

Program phases and successor predictions may come from an LLM or an Agent
framework, but they are untrusted scheduling hints. A deterministic control
plane validates state lineage, capability, side-effect class, composition
evidence, and fencing before signing a plan. The model may propose the next
operation; it cannot authorize itself to move state or commit an external
effect.

## 5. Target architecture / 目标架构

<div align="center">
<table>
<tr><th colspan="3">Agent frameworks / SDKs<br><small>LangGraph, AutoGen, custom DAGs, OpenAI-compatible clients</small></th></tr>
<tr><td colspan="3"><b>Program plane</b><br><small>ProgramIR · ProgramContinuation · interrupts · tool futures · capability and effect policy</small></td></tr>
<tr><td><b>Offline workflow compiler</b><br><small>dependency/effect analysis<br>safe points<br>successor graph</small></td><td><b>Continuation planner</b><br><small>hard gates<br>phase-elastic placement<br>Pareto frontier</small></td><td><b>Evidence and policy</b><br><small>receipts<br>tenant rights<br>quality and SLO</small></td></tr>
<tr><td colspan="3"><b>Execution composition plane</b><br><small>engine · scheduler · kernel provider · KV store · transport · memory tier · device backend</small></td></tr>
<tr><td><b>Model execution</b><br><small>RouteIR · FusionInfer · vLLM · SGLang · TensorRT-LLM · Ollama</small></td><td><b>State fabric</b><br><small>KV · context pages · RAG pages · tool results · sandbox images · checkpoints</small></td><td><b>Semantic DMA</b><br><small>prefetch · migrate · replicate · hibernate · restore</small></td></tr>
<tr><td colspan="3"><b>Node and cluster substrate</b><br><small>CUDA · ROCm · Ascend · CPU · HBM · DRAM · NVMe · RDMA/NIXL/TCP · Kubernetes</small></td></tr>
<tr><td colspan="3"><b>Cross-cutting kernel services</b><br><small>leases/fencing · tracing · failure injection · security · metering · program receipts</small></td></tr>
</table>
</div>

### 5.1 Control loop

```text
ProgramIR + current continuation
  -> enumerate legal successor phases
  -> resolve required state and residency rights
  -> enumerate verified execution compositions
  -> hard-gate identity, authority, protocol, evidence, and recovery
  -> estimate compute + queue + state motion + tool ETA + cold start
  -> construct Pareto frontier
  -> select and sign a short-lived ContinuationPlan
  -> Agent executes until the next safe point
  -> emit ContinuationReceipt and update state lineage
```

The Controller remains off the token path. The SDK or workflow runtime requests
a signed continuation plan, then connects directly to the selected Agent.

## 6. Proposed public contracts / 拟新增公共契约

Names are provisional until schema review, but their separation is a design
requirement.

### 6.1 Program identity and phase

```python
ProgramID
ProgramRevision
WorkflowPhase = THINK | TOOL_CALL | TOOL_WAIT | RESUME | VERIFY | COMMIT
SafePointID
```

`WorkflowPhase` cannot be inferred only from prompt text. A workflow frontend
declares it, or a classifier emits an experimental/shadow annotation that
policy may ignore.

### 6.2 ProgramContinuation

```text
program_id, continuation_id, parent_ids
program_revision, phase, program_counter, safe_point
tenant and security domain
model/session identity and allowed model group
required StateHandle references
unresolved ToolFuture references
capability token references
workflow deadline, cost and energy budgets
checkpoint and recovery policy
causal/version metadata
privacy and retention policy
```

### 6.3 StateHandle

```text
state_id, state_kind, lineage_id, version
model/tokenizer/layout identity where applicable
owner tenant/workflow/security domain
size, checksum, location and memory tier
residency rights and expiry
consistency class and recovery class
```

Initial `state_kind` values:

- `model_weights`, `adapter_weights`, `kv_cache`;
- `context_page`, `retrieval_page`, `tool_result`;
- `sandbox_image`, `sandbox_checkpoint`;
- `workflow_state`, `event_log`, `summary_state`.

The catalog unifies discovery and policy, not the physical representation.
RouteInfra must not pretend KV tensors, tool results, and CRDT metadata share the
same consistency or transfer protocol.

### 6.4 ToolFuture and side effects

`ToolFuture` tracks endpoint identity, schema version, readiness, timeout,
cancellation, retry policy, and result `StateHandle` without embedding secrets.

`SideEffectSpec` classifies an operation as:

| Class | Allowed optimization |
| --- | --- |
| Read-only | May prefetch and retry within budget. |
| Idempotent | May retry with a stable idempotency key. |
| Compensatable | May execute under an explicit Saga and compensation handler. |
| Irreversible | Requires a commit barrier and, when policy demands, human approval. |

### 6.5 Authority and plans

`CapabilityTokenRef` is a short-lived, attenuated authority reference—not a
prompt instruction. `ContinuationPlan` binds:

- continuation and safe-point identity;
- selected model and exact execution composition;
- compute node and Agent endpoint;
- required state versions and allowed transfers;
- side-effect and capability policy;
- lease, fencing token, issue time, expiry, and signature.

An old plan cannot commit after a newer fencing token has been issued.

## 7. Compiler/runtime boundary / 编译器与运行时边界

### 7.1 Offline and admission-time work

- import a workflow DAG or typed SDK program into ProgramIR;
- perform RAW/WAR/WAW dependency and state alias analysis;
- infer side-effect classes only when declared schemas make this safe;
- insert barriers, checkpoints, compensation edges, and safe points;
- generate legal phase placement templates;
- compile model phases through existing RouteIR where supported;
- reject ambiguous authority or irreversible speculative branches.

### 7.2 Request-time work

- read current device, queue, model residency, state locality, transport, and
  tool-future facts;
- select only among valid templates and verified compositions;
- decide prefetch, migration, hibernation, recompute, or colocation;
- stop at the next safe point and emit an auditable receipt.

Learned policies may rank legal candidates. They cannot manufacture a legal
candidate or bypass identity, security, evidence, side-effect, or recovery
gates.

## 8. Distributed correctness / 分布式正确性

The OS analogy is useful, but correctness must be explicit:

- **Leases plus fencing tokens** prevent a stale resumed continuation from
  writing after failover.
- **Causal metadata/vector clocks** may order workflow events across regions.
- **CRDTs** are permitted only for declared merge-safe metadata such as
  counters, observed sets, and monotonic progress. They are not a shortcut for
  merging KV tensors, model state, arbitrary memories, or external effects.
- **Saga compensation** handles long-running, compensatable actions.
- **Idempotency keys** protect replay when a tool supports them.
- **Commit barriers** protect irreversible actions.
- **Wait-for graphs and deadlines** detect tool/resource deadlocks; recovery is
  policy-driven cancellation, compensation, or human escalation.

RouteInfra does not promise universal exactly-once execution against arbitrary
external tools. It records the precise guarantee available for each effect.

## 9. Ecosystem role / 生态定位

RouteInfra composes mature projects rather than vendoring them:

| Layer | Examples | RouteInfra responsibility |
| --- | --- | --- |
| Workflow frontend | LangGraph, AutoGen, custom DAG/SDK | Import typed phases, effects, futures, and safe points into ProgramIR. |
| Engine/scheduler | vLLM, SGLang, FusionInfer, TensorRT-LLM | Select an exact verified whole-engine or exposed scheduler capability. |
| KV/state | LMCache, FlexKV, Mooncake Store, FusionInfer KV | Select compatible state placement/lifecycle with independent composition receipts. |
| Transport | Mooncake Transfer Engine, NIXL, RDMA, TCP | Price and verify movement paths against topology and layout. |
| Kernel/collective | Torch, Inductor, Triton, CUDA/HIP, NCCL | Bind RouteIR lowering and measured execution profiles. |
| Cluster | bare metal, Docker, Kubernetes | Enforce leases, device binding, isolation, recovery, and placement. |

RouteInfra does not auto-install or mutate these components. Plugins discover and
operate explicitly provisioned environments.

## 10. Differentiation / 差异化

The differentiation is the decision object and proof boundary, not a longer
list of integrations.

| System category | Primary object | RouteInfra distinction |
| --- | --- | --- |
| RouteLLM-style routing | model choice for a prompt/request | Extends candidate generation, quality gates, and calibration to a continuation execution plan. |
| Benchmark/recommendation platform | deployment recommendation from benchmark results | Makes live decisions under expiring device, state, queue, topology, and composition receipts. |
| Engine runtime | requests/tokens inside one runtime | Composes engines and state systems without claiming unsupported operator control. |
| Fleet control plane | cluster routing, P/D and distributed KV | Adds open ProgramIR, effect/capability contracts, checkpoint boundaries, and program receipts. |
| Agent orchestrator | logical workflow and tool control | Supplies infrastructure placement/state lifecycle without replacing application semantics. |

Against runInfra specifically, RouteInfra should not claim uniqueness merely
because it benchmarks or chooses an engine. The defensible boundary is:

- open-source and self-hosted control/data plane;
- live device- and state-aware continuation placement;
- component composition under independent receipts;
- RouteIR plus ProgramIR instead of only runtime parameter selection;
- signed short-lived plans and auditable program-level receipts;
- FusionInfer/KV/scheduler as a first-class reproducible research backend.

## 11. Backward compatibility / 兼容原研究方向

Existing FusionInfer, KV cache, scheduler, benchmark, and evidence work becomes
the first deeply inspectable backend for the program kernel; it is not
deprecated.

1. A standalone `RouteRequest` is wrapped as a one-phase ProgramIR program.
2. Existing `ExecutionComposition` and `RouteReceipt` remain valid within one
   continuation; new fields are versioned and additive until a protocol-major
   release.
3. FusionInfer remains the reference path for KV lifecycle, scheduling,
   prefill/decode, batching, and operator/runtime co-design experiments.
4. Historical benchmark schemas remain readable; program metrics use a new
   schema version and an explicit migration tool.
5. Program tests do not replace original engine/KV/scheduler equivalence gates.

## 12. Research hypotheses / 可证伪研究假设

1. **H1 — Continuation locality:** joint compute+state placement reduces
   end-to-end workflow P99 more than queue-only routing under repeated tool
   waits.
2. **H2 — Semantic DMA:** read-only successor prefetch reduces resume latency
   without unacceptable speculation waste or memory pressure.
3. **H3 — Phase elasticity:** online colocate/disaggregate/hibernate/recompute
   selection improves workflow goodput over a fixed P/D policy on bursty Agent
   workloads.
4. **H4 — Residency rights:** explicit rights prevent unsafe reuse and make
   every denied state movement explainable without destroying useful locality.
5. **H5 — Hierarchical compilation:** ProgramIR templates plus RouteIR profiles
   outperform a flat cross-product search while preserving hard-gate safety.
6. **H6 — Evidence-gated learning:** an offline ranker or shadow policy improves
   ranking only after deterministic gates produce the legal candidate set.

Each hypothesis needs a fixed workload, baseline, failure injection, receipt
schema, and promotion criterion before results are advertised.

## 13. Non-goals / 非目标

- Replacing LangGraph, AutoGen, or application workflow semantics.
- Persisting raw hidden chain-of-thought as a system requirement.
- Arbitrary token-boundary hot-swapping of kernels, engines, or KV layouts.
- Inferring composition validity from independent component receipts.
- Treating import checks, mocks, tiny fixtures, or synthetic graphs as
  production performance evidence.
- Claiming universal cross-engine KV compatibility.
- Using CRDT merge or an LLM judge to conceal an undefined consistency model.
- Allowing learned policies to bypass security, compatibility, or evidence
  gates.

## 14. Evidence ladder / 证据阶梯

Every public capability is reported at one of three tiers:

1. **Contract/local:** schema, deterministic logic, failure paths, tiny fixture
   or CPU test.
2. **Single-node real:** released checkpoint, exact runtime/device, real
   load/generate/resume, reproducible receipt.
3. **Distributed production gate:** multi-node hardware, real state transport,
   failure injection, restart/upgrade, long-running SLO and recovery evidence.

No higher-tier claim may be inferred from a lower tier. Negative receipts are
publishable and remain part of the compatibility matrix.

The executable delivery sequence is maintained in [`ROADMAP.md`](../ROADMAP.md).
