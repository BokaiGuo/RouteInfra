# RouteInfra Roadmap / 路线图

This roadmap coordinates three connected tracks: the
[Program OS vision](docs/PROGRAM_OS_VISION.md), the inference substrate, and
the [Dual-Oracle performance-evolution research](docs/DUAL_ORACLE_RESEARCH_PROPOSAL.md).
All tracks preserve and reuse the existing FusionInfer, KV, scheduler,
RouteIR/kernel autotuning, benchmark, and component-composition code.

本路线图把 RouteInfra 从 request 级执行路由推进为有状态 LLM 程序执行内核。
阶段状态表示证据成熟度，不表示“写了代码”或“到了日期就自动完成”。

## Status language / 状态语言

| State | Meaning |
| --- | --- |
| `implemented` | Code and public contracts exist. |
| `contract-verified` | Deterministic/unit/in-process behavior passes its declared tests. |
| `single-node-verified` | A released model and real runtime/device produced a reproducible receipt. |
| `distributed-verified` | Multi-node execution, transport, recovery, and failure injection passed. |
| `experimental` | Explicitly opt-in; cannot enter default production candidates. |
| `unavailable` | A dependency, ABI, device, protocol, or evidence gate failed. |

An import, mock, proxy, tiny fixture, synthetic graph, or unit test cannot by
itself promote a capability to `single-node-verified` or
`distributed-verified`.

## Current baseline / 当前基线（2026-09-23）

### Contract-verified foundations

- RouteInfra contracts, failure codes, expiring receipts, quality gates, signed
  plans, and request-level evidence routing.
- Plugin/device/composition contracts with fail-closed combination receipts.
- RouteIR synthetic tiny-graph capture, validation, generic Torch execution,
  DCE, memory planning, cache manifests, and autotune contracts.
- FusionInfer scheduler, paged/radix/hybrid KV, benchmark, observability, and
  research compatibility surfaces.
- Request-level speculative decoding, multi-datacenter routing, dynamic
  batching, distributed tracing, and distributed primitives have code and test
  surfaces; they are not automatically real-cluster evidence.
- The current checkout collects 342 tests, but public documents contain
  conflicting counts and version/readiness claims. Test collection is not a
  full-suite pass.

### Still gated

- Released-checkpoint Llama/Qwen2/Mixtral RouteIR parity.
- Exact real receipts for external engine and KV compositions.
- PostgreSQL/Redis restart and contention evidence.
- Kubernetes reconciliation, GPU rolling upgrade, and lost-node recovery.
- Real same-engine cross-node KV correctness and recovery.
- ProgramContinuation, ProgramIR, safe-point checkpoint/resume, state residency
  rights, Semantic DMA, and workflow receipts.

Version numbers after the current package release are intentionally not assigned
until Stage 0 reconciles `pyproject.toml`, README, changelog, tags, and evidence.

## Workstream map / 工作流依赖

```text
Stage 0: truth surface and immutable baseline
   |--------------------------|
   v                          v
Track A: inference substrate  Track B: program kernel
A1 real model/runtime proof   B1 contracts + ProgramIR
A2 state/component proof      B2 checkpoint + interrupts
A3 cluster production proof   B3 state fabric + rights
                              B4 Semantic DMA
                              B5 phase-elastic planner
                                  |
Track C: dual-oracle performance evolution
C0 research contract/baseline -> C1 search/archive -> C2 real harness
                                  -> C3 symbolic bridge -> C4 controlled study
                                  -> C5 RouteInfra targets -> C6 SWE transfer
                                  -> C7 optional trajectory learning
   |                          |
   +------ A/B/C receipts ----+
                 v
        integrated RouteInfra gates
```

Tracks A, B, and C can progress in parallel where their dependencies allow. A
Program OS production claim still requires its A/B gates; a performance-
evolution result requires its own C-track receipts. Neither program-level
features nor optimizer proofs can launder an unverified engine, KV path, source
lift, or hardware measurement into a verified capability.

## Track C — Dual-Oracle Performance Evolution / 双神谕性能进化

The original insight is to use a purpose-designed ReAct loop to iteratively
improve HPC code speedup with an LLM, and to study its relationship to RSI and
evaluation harnesses. The research extension is **Dual-Oracle
Neuro-Symbolic Test-Time Evolution**: symbolic counterexamples provide scoped
semantic feedback, hardware profiles provide physical feedback, and
MAP-Elites/UCB/stepping-stone search addresses non-monotonic optimization. SWE
analysis binds kernel changes back to real repository contracts and tests.

This track has an initial executable local harness but is not yet a general HPC
agent, a universal formal verifier, or a production feature. The full original
insight, method, harness design, TCB/IR bridge, hypotheses, baselines, ablations,
metrics, and risks are in
[`docs/DUAL_ORACLE_RESEARCH_PROPOSAL.md`](docs/DUAL_ORACLE_RESEARCH_PROPOSAL.md).

### C0–C1 — Contracts, candidate lineage, and search archive

- Define explicit symbolic outcomes (`PASS`, `FAIL`, `UNKNOWN`, `TIMEOUT`,
  `UNSUPPORTED`, `NOT_APPLICABLE`) with proof scope; never convert unknown to
  pass.
- Bind candidates to immutable parent/source/patch/build identities and
  optimization trial receipts.
- Implement MAP-Elites niche retention, UCB-style parent selection, failure
  memory, and bounded structural stepping-stone incubation.
- Reuse `routeinfra/ir/`, `KernelAutotuner`, benchmark provenance, device facts,
  and existing evidence models; do not fork graph optimization or benchmarking.
- Keep model-provider and oracle interfaces swappable; no mandatory LLM
  vendor, solver, profiler, or compiler dependency in the core.

**Current implementation:** `routeinfra/research/performance_evolution/`
contains symbolic status/lane contracts, an in-memory MAP-Elites/UCB/
stepping-stone archive, a bounded ReAct-style search controller, an ordered
evaluation funnel, and an executable local harness. The harness hashes and
read-only mounts candidate source, runs bounded commands in bubblewrap,
validates MLIR, checks declared SMT-LIB obligations with Z3, profiles a
candidate against a baseline, and returns a content-bound evaluation receipt.
The receipt is currently in-memory; the Z3 obligations are only as trustworthy
as their generator, MLIR parsing is not semantic equivalence, and profiling is
process wall-time rather than hardware-counter measurement. Focused tests are
in `tests/test_performance_evolution_*.py`; usage and scope are in
[`docs/PERFORMANCE_EVOLUTION_HARNESS.md`](docs/PERFORMANCE_EVOLUTION_HARNESS.md).
This is an executable local research slice, not a general-purpose HPC coding
agent or a production verifier.

**Gate:** deterministic unit tests for proof-state gating, archive selection,
replay, noisy/unavailable measurements, and incubator expiry. These tests
establish contracts only; they are not performance or verifier evidence.

### C2–C3 — Real harness and first symbolic bridge

- Extend the local isolated build/evaluation with patch-region allowlists,
  hidden/randomized inputs, anti-dead-code-elimination checks, and durable raw
  artifacts.
- Add a hardware-aware profiler/compiler report for an actual CPU/GPU target;
  preserve device/driver/runtime provenance and distinguish it from the
  current process wall-time measurement.
- Lift a narrow affine loop/access subset to MLIR or an explicit equivalent
  representation; initially review source-to-model contracts.
- Generate dependence/bounds obligations for one transformation family and
  emit scoped counterexamples or explicit unknown/unsupported outcomes.
- Treat Alive2, Z3/ISL, Lean, numerical analysis, and sanitizer support as
  separate adapters with separate claims; do not imply end-to-end CUDA proof.

**Gate:** real measurements and positive/negative verifier fixtures with
scope-bound receipts. Unsupported source constructs fail closed for formal
claims.

### C4–C5 — Controlled search study and RouteInfra-native target

- Compare binary pass/fail, counterexample feedback, profiler-only,
  quality-diversity archive, and the combined method under equal budgets.
- Use multiple seeds and deliberately non-monotonic tasks; measure
`Verified-fast_p`, counterexample repair, verifier coverage/cost, archive
coverage, search scaling, and end-to-end regression.
- Apply first to existing RouteIR/native-kernel/FusionInfer paths, retaining
  their tests and benchmark schema and adding versioned optimization receipts.
- Require project-level correctness and end-to-end serving evidence; local
  kernel speedup alone is insufficient.

**Gate:** preregistered or otherwise frozen evaluation protocol, matched
baselines, reproducible receipts, and publication of negative/null results.
“Scaling collapse/restoration” remains a hypothesis until replicated.

### C6–C7 — SWE transfer and optional RSI learning

- Extend to revision-pinned real repositories with hotspot provenance,
  call-site/AST context, ABI checks, integration tests, license review, and
  human patch review.
- Only after stable search results, curate privacy/license-safe verified
  trajectories and compare SFT/preference/RL variants under equal data and
  compute budgets on held-out operators, devices, and repositories.

**Gate:** local speedups must survive project integration; model-level RSI
requires demonstrated held-out generalization after actual weight updates.
Otherwise retain these stages as experimental/future work.

## Stage 0 — Truth surface and baseline / 事实面与基线

### Deliverables

- Reconcile package version, README badges, release docs, changelog, test counts,
  compatibility matrix, and implementation status.
- Remove or label performance numbers that lack an exact artifact, model,
  runtime, device, workload, repetitions, and receipt.
- Generate a machine-readable capability index from current receipts.
- Add a documentation consistency gate that fails when a public `verified` or
  `production` claim has no unexpired evidence reference.
- Freeze a baseline manifest for current request routing, FusionInfer, KV,
  scheduler, benchmark schema, and negative receipts.

### Acceptance gate

- One command regenerates test count, package version, capability state, and
  evidence links used by public status pages.
- README, package metadata, release notes, and implementation status agree.
- Current full suite result is recorded with environment metadata; collected,
  passed, skipped, failed, and hardware-gated tests are separate.
- Existing real negative evidence, including ABI/runtime failures, remains
  visible rather than being deleted.

### Claim allowed after the gate

“RouteInfra has a contract-verified evidence and composition control-plane
foundation.” No production or performance-leadership claim follows from this
stage.

## Track A — Finish the inference substrate / 完成推理基础层

### A1 — Real model and engine evidence

Deliver:

- Llama, Qwen2, and Mixtral tiny released-checkpoint prefill/decode logits and
  greedy-token parity against the reference runtime.
- Real vLLM and SGLang load, health, streaming generation, cancellation,
  timeout, OOM, crash/restart, unload, and ABI/version receipts.
- Model-specific Ollama and TensorRT-LLM receipts; an ABI failure remains
  `unavailable`.
- Exact runtime isolation manifests for every verified adapter.

Gate:

- Receipts bind model revision, tokenizer, runtime, driver, device, profile,
  timestamps, and artifact hashes.
- Package presence without generation is rejected.
- Dynamic batch, long-context, prefill/decode, and KV lifecycle checks pass on
  the declared device independently.

### A2 — Real component composition and state evidence

Deliver exact, independent receipts for supported combinations, beginning with:

- vLLM + LMCache, FlexKV, and Mooncake;
- SGLang + LMCache, FlexKV, and Mooncake;
- FusionInfer + compatible local and remote KV paths.

Each combination must cover load/generate, state hit/miss, transfer bytes and
latency, corruption rejection, restart, and lease expiry. Component receipts do
not imply a composition receipt.

Gate:

- Same-engine cross-node KV passes exact model/tokenizer/layout/layer/head/
  position checks and output equivalence.
- Cross-engine conversion stays `experimental` until every tensor path is
  exportable and numerically validated per model/layout.
- Unsupported connectors fail closed without local or mock fallback.

### A3 — Cluster production substrate

Deliver:

- live PostgreSQL integration, reconnect, migration, and Controller restart;
- Redis lease, deduplication, cold-load queue, expiry, and contention recovery;
- CRD reconciler, schema validation, Helm render/install, Agent DaemonSet,
  device plugin integration, rolling upgrade, and node-loss recovery;
- multi-node long-running SLO and failure-injection campaign;
- tenant authentication/authorization, secret rotation, audit retention, and
  supply-chain review.

Gate:

- A signed plan remains valid only for its exact node, Agent, model,
  composition, lease, and expiry.
- Controller restart never requires proxying the token stream.
- Node loss and split-brain tests cannot produce a stale successful commit.

## Track B — Program kernel / 程序执行内核

### B1 — Program contracts and ProgramIR

Public contracts:

- `ProgramID`, `ProgramRevision`, `WorkflowPhase`, `SafePointID`;
- `ProgramContinuation`, `StateHandle`, `ToolFuture`;
- `ResidencyPolicy`, `CapabilityTokenRef`, `SideEffectSpec`;
- `ContinuationPlan`, `ContinuationReceipt`, `WorkflowReceipt`.

Compiler work:

- Define a versioned ProgramIR for phase/control-flow, typed state, effects,
  capabilities, tool futures, compensation, and safe points.
- Add a one-node importer that wraps existing `RouteRequest` without changing
  request behavior.
- Add a typed DAG importer; framework-specific LangGraph/AutoGen importers
  remain optional plugins.
- Implement validation, deterministic serialization, schema migration, and
  privacy-safe hashing.
- Publish the Continuation ABI as framework-neutral JSON Schema plus a Python
  reference implementation; engine and workflow plugins depend on the ABI, not
  on one another's internals.

Acceptance gate:

- Round-trip and schema-version tests cover every contract.
- Invalid phase transitions, missing state, ambiguous authority, unknown
  side-effect class, and stale lineage fail closed.
- Existing request routing and benchmark schemas remain reproducible under the
  compatibility wrapper.
- Cross-language ABI fixtures produce byte-stable identities and the same
  fail-closed validation results.
- Receipts do not persist raw prompts or hidden reasoning by default.

Program contracts alone do not constitute checkpoint/resume or workflow-aware
performance evidence.

### B2 — Checkpoint, interrupt, and resume kernel

Deliverables:

- Safe points before/after model phases and tool effects.
- Cooperative cancel, pause, resume, deadline, human interrupt, and tool-wait
  transitions.
- Local durable checkpoint store with checksum, lineage, version, expiry, and
  recovery policy.
- Typed summary/context state and encrypted payload hooks; no requirement to
  persist hidden chain-of-thought.
- Resume fencing: a superseded continuation cannot commit.

Failure injection:

- crash before checkpoint;
- crash after checkpoint but before receipt publication;
- duplicate resume;
- stale plan and expired capability;
- tool result arriving after cancellation;
- corrupted or partially written checkpoint.

Acceptance gate:

- Deterministic local workflow fixtures resume from every declared safe point.
- Side effects are not duplicated across crash/replay for idempotent fixtures.
- Irreversible effects cannot execute without a commit barrier.
- Recovery emits a complete `ContinuationReceipt` chain.

### B3 — Unified state catalog and residency rights

Deliverables:

- State catalog for model weights, adapters, KV, context/RAG pages, tool
  results, sandbox images/checkpoints, workflow state, and event logs.
- Per-type providers preserve their physical formats and protocols.
- Lineage, version, checksum, owner, security domain, TTL, memory tier,
  consistency class, and recovery class.
- Rights for read/keep/move/replicate/share/evict/transform/commit.
- A residency planner that can reject a technically compatible but unauthorized
  move.

Acceptance gate:

- Cross-tenant and cross-workflow reuse is denied unless an explicit sharing
  policy and receipt exist.
- Layout-compatible but lineage-incompatible KV is rejected.
- Eviction respects active continuation leases and pinned state.
- Corruption, stale version, and unauthorized replication produce structured
  failure codes and negative receipts.

### B4 — Semantic DMA in shadow mode

Deliverables:

- Successor-phase candidate graph from ProgramIR.
- Async prefetch APIs for model, KV, context page, tool result, and sandbox
  warmup.
- Budgeted prefetch queue with cancellation, bandwidth/memory pressure, and
  provenance.
- Shadow successor predictor; deterministic heuristics remain the production
  default.
- Metrics for resume latency, state movement amplification, locality hit, and
  speculation waste.

Hard safety rules:

- Only reversible, read-only movement is speculative by default.
- A prefetch never grants new residency or capability rights.
- An incorrect prediction is dropped without changing workflow-visible state.
- Tool side effects are excluded unless separately declared idempotent or
  compensatable, and stay opt-in experimental.

Acceptance gate:

- Tool-wait fixtures demonstrate lower resume latency on at least one real
  engine/state composition.
- Memory pressure and bandwidth contention cannot starve foreground work.
- Shadow predictions never alter selected production plans.

### B5 — Phase-elastic continuation planner

At safe boundaries choose among:

```text
colocate | P/D disaggregate | migrate | hibernate | replicate | recompute
```

and bind:

```text
model + composition + compute node + state sources + transport + checkpoint policy
```

Router work:

- Extend hard gates from request candidates to continuation candidates.
- Add tool ETA, state locality, movement cost, cold-start, resume latency,
  energy, recovery risk, and workflow deadline.
- Build a multi-objective Pareto frontier before deterministic ranking.
- Preserve loaded-model and exact-state-locality preference after
  compatibility/evidence gates.
- Add admission control when no feasible future continuation can meet the
  workflow deadline.

Acceptance gate:

- Fixed-policy baselines: queue-only, always-colocate, static P/D, and
  request-level RouteInfra.
- Workloads: short chat, long context, repeated tool wait, fan-out/fan-in,
  human pause, bursty prefill, and recovery.
- Report TTFT, ITL/TPOT, end-to-end P50/P95/P99, workflow goodput, cost, energy
  when measurable, state bytes moved, resume latency, and failure rate.
- No arbitrary token-boundary engine, kernel, or KV-layout switch.

### B6 — Distributed program correctness

Deliverables:

- Causal event DAG and vector/version metadata across Controllers/Agents.
- Lease and fencing service for exclusive continuation commits.
- Wait-for graph, deadline propagation, deadlock detection, cancellation, and
  human escalation.
- Saga coordinator and compensation receipts for declared compensatable tools.
- Idempotency-key propagation for tool connectors that support it.
- Anti-entropy and replay for event metadata; state payload repair remains
  provider-specific.
- Membership and node-suspicion integration with authoritative lease fencing.

Correctness boundaries:

- CRDTs are used only for declared merge-safe metadata, counters, and observed
  sets.
- KV tensors, model state, irreversible actions, and arbitrary memories are not
  merged through generic CRDT or LLM arbitration.
- RouteInfra reports at-most-once, at-least-once, idempotent replay, Saga, or
  fenced commit per effect; it does not claim universal exactly-once.

Acceptance gate:

- Region partition, duplicate delivery, delayed tool result, Controller
  failover, Agent loss, clock skew, and split-brain tests.
- No stale lease can commit after failover.
- WorkflowReceipt reconstructs the causal path and every compensation without
  raw private reasoning.

### B7 — Model-internal topology and runtime co-design

This stage deepens the existing RouteIR/FusionInfer research path after the
program kernel has stable phase and state contracts.

Deliverables:

- attention/FFN/expert placement templates for supported MoE models;
- topology-aware TP/PP/EP and collective-provider selection;
- dynamic-batch and prefix-locality-aware kernel profiles;
- serving-compatible KV compression/layout profiles with lifecycle tests;
- multi-tenant speculative decoding as resource allocation, not a fixed toggle;
- RouteIR profile receipts consumable by the continuation planner.

Acceptance gate:

- Real MoE checkpoint, multi-GPU/multi-node topology, token/logit parity,
  expert-load and collective metrics.
- Every optimized profile compares against the same model, device, runtime,
  workload, and correctness gate.
- A fast standalone kernel is not promoted unless end-to-end serving and
  workflow metrics improve.

### B8 — Evidence-gated learning and autonomy

Deliverables:

- Offline ranker trained from privacy-safe continuation/workflow receipts.
- Calibrated quality and successor-state predictors.
- Shadow contextual policy for composition, placement, prefetch, and
  hibernate/recompute decisions.
- Drift, minimum sample, confidence, rollback, tenant, and human-promotion
  gates.
- Versioned policy artifacts and counterfactual replay reports.

Acceptance gate:

- Learned policy cannot bypass deterministic legal-candidate hard gates.
- Shadow decisions are compared against production decisions without affecting
  traffic.
- Online exploration is disabled by default and requires explicit operator
  promotion after SLO, safety, rollback, and drift gates pass.
- Every policy change is reversible and bound to a receipt/schema version.

## First 90-day execution slice / 首个 90 天执行切片

### Weeks 1–2: truth and contract freeze

- Complete Stage 0 claim/version/test reconciliation.
- Freeze ProgramIR v0 and contract JSON schemas.
- Add compatibility wrapping from `RouteRequest` to one-phase continuation.
- Add negative tests for authority, phase, lineage, and privacy failures.

### Weeks 3–6: local continuation kernel

- Implement local safe-point event log, checkpoint, pause/resume, cancellation,
  tool-wait future, fencing, and continuation receipts.
- Run deterministic crash/replay fixtures.
- Preserve all existing FusionInfer/KV/scheduler tests.

### Weeks 7–10: state catalog and rights

- Register KV, context page, tool result, model residency, and sandbox handles.
- Implement rights and lineage hard gates.
- Add one real single-node engine+KV continuation receipt.

### Weeks 11–13: Semantic DMA shadow prototype

- Build successor graph and deterministic read-only prefetch.
- Record shadow decisions and new metrics.
- Compare no-prefetch vs heuristic-prefetch on a tool-wait workload; do not
  publish a speedup unless the exact artifact and receipt pass.

## Production gate / 生产发布门禁

RouteInfra may declare the Program OS path production-ready only when:

- Track A A1–A3 pass for every publicly supported device/component combination.
- B1–B6 contracts, recovery, security, state rights, and distributed failures
  pass.
- Llama/Qwen2/Mixtral released-checkpoint parity passes on claimed paths.
- Every supported continuation composition has an independent real receipt.
- PostgreSQL, Redis, Kubernetes GPU rolling upgrade, node loss, split brain,
  and same-engine cross-node KV recovery pass.
- Workflow reports include state movement, resume, tool wait, recovery, and
  end-to-end goodput—not only tokens/s.
- Privacy, authorization, secret, audit, and retention reviews pass.
- Public docs, compatibility matrix, artifacts, and machine-readable receipts
  are generated from the same release manifest.

Anything short of these gates remains `contract-verified`,
`single-node-verified`, `experimental`, or `unavailable` as appropriate.

## Preserved research surface / 明确保留的研究面

- FusionInfer remains a first-class deep execution and experimentation backend.
- KV cache, scheduler, batching, speculative decoding, RouteIR, kernel
  autotuning, benchmark, observability, and evidence remain first-class work.
- The Program OS layer adds lifecycle and placement semantics; it does not
  replace the original research direction or weaken its equivalence gates.
- Negative and blocked results remain publishable receipts.
