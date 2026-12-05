# RouteInfra Architecture

## Program Kernel Direction

The frontier inference framework increasingly looks less like a faster
`model.generate()` implementation and more like a distributed operating system
for LLM programs. RouteInfra's current request-level control plane is therefore
the substrate for a program-level control loop.

The target scheduling object is a `ProgramContinuation`: the next safe phase of
a stateful LLM workflow plus the state, authority, causal metadata, and recovery
policy needed to resume it.

```text
ProgramIR phase graph
  -> legal successor continuation
  -> required state + residency rights
  -> verified ExecutionComposition
  -> compute/state placement
  -> signed short-lived ContinuationPlan
  -> execute to the next safe point
  -> ContinuationReceipt / WorkflowReceipt
```

ProgramIR and RouteIR are intentionally separate. ProgramIR owns workflow
control flow, tool futures, side effects, capabilities, safe points, and
checkpoint semantics. RouteIR continues to own one model execution graph,
operator lowering, KV layout, collectives, memory planning, and device-specific
profiles. They meet only at a continuation safe point; RouteInfra does not hot
switch an engine, kernel, scheduler, or KV layout at an arbitrary token
boundary.

The complete target contracts, safety model, differentiation, and evidence
boundary are defined in
[`docs/PROGRAM_OS_VISION.md`](docs/PROGRAM_OS_VISION.md). Delivery gates are in
[`ROADMAP.md`](ROADMAP.md). These sections describe a target architecture; the
current verified/experimental boundary remains authoritative in
[`docs/IMPLEMENTATION_STATUS.md`](docs/IMPLEMENTATION_STATUS.md).

## Verified Performance Evolution Research

The HPC LLM+ReAct research is a distinct but connected workstream: SWE context
locates and constrains an optimization target; RouteIR and existing kernel
autotuning provide the execution representation where applicable; a scoped
symbolic oracle returns proof outcomes/counterexamples; the existing benchmark
and evidence stack supplies hardware measurements; and a quality-diversity
search archive preserves non-monotonic candidates.

This is not implemented as a general-purpose coding agent today. The research
proposal, source-to-IR/TCB limitations, evaluation funnel, and falsifiable
experiments are specified in
[`docs/DUAL_ORACLE_RESEARCH_PROPOSAL.md`](docs/DUAL_ORACLE_RESEARCH_PROPOSAL.md).
Do not conflate `routeinfra/core/optimization` (inference graph optimization)
with the new performance-evolution search module. The latter must compose with
the former through explicit candidate/evidence interfaces and must not fork
RouteIR, `KernelAutotuner`, benchmark provenance, or capability receipts.

## Control and Data Planes

```text
                         PostgreSQL / SQLite
                                  |
SDK -> Controller -> Evidence Router -> signed ExecutionPlan
 |        ^                ^
 |        |                +-- capability, quality, queue and KV receipts
 |        +-- Agent heartbeats
 |
 +-----------------------> selected Node Agent -> runtime -> token stream
                                  |
                                  +-- FusionInfer / Ollama / vLLM / SGLang / TRT-LLM
```

The Controller never proxies generated tokens. A plan is bound to a request, model variant, execution profile, node, Agent endpoint, lease and expiration by HMAC. The Agent verifies it before loading or executing anything.

## Joint Plan

```text
logical model group
  -> exact ModelVariant
  -> RouteIR or external-engine ExecutionProfile
  -> runtime/backend
  -> live node/device
  -> optional compatible KV source
```

Candidates enter through exact `CapabilityReceipt` and `QualityReceipt` records. Import detection is only an executable probe and cannot satisfy the execution gate.

## Layered Composition

The compositional object is an `ExecutionComposition`, not a string naming one
engine:

```text
ModelVariant
  -> RouteIR execution profile
  -> operator/kernel provider
  -> scheduler
  -> inference engine
  -> KV store + KV transport
  -> memory tiers
  -> device backend / NUMA / NIC / node
```

`PluginRegistry` discovers built-in and Python entry-point plugins. The
`CompositionCompiler` forms role-aware candidates, then checks model identity,
device fingerprint, runtime/driver facts, protocol requirements, lifecycle
state, and component receipts. It emits a separate `CompositionReceipt`; no
amount of individually valid component receipts can imply that a combination is
valid. This is the control-plane distinction from an engine benchmark or a
static runtime selector.

## RouteIR

RouteIR is an SSA graph with stable target names, symbolic shape metadata, dtype/device/layout, phase tags, and side effects. FX and `torch.export` frontends import every graph node. The compiler currently provides validation, dead-code elimination, liveness-based memory slots, deterministic cache manifests, Torch/Inductor lowering, verified Torch hotspot kernels, and experimental Triton RMSNorm with numerical autotuning.

Llama, Qwen2 and Mixtral are accepted architecture contracts. Released-model parity and optimized native lowering for every hotspot remain evidence gates. External runtimes are whole-graph targets; RouteInfra does not claim to replace individual operators where no stable API exists.

## Runtime Lifecycle

Each Node Agent owns local runtime processes and model memory. Cold loads are single-flight per exact model/profile identity. Waiting requests share the result. Capacity recovery uses LRU eviction and can only remove instances with zero active leases that are not pinned.

Managed external adapters perform executable probe, process start, `/v1/models` readiness, real generation smoke, and only then capability receipt publication. Any failed step remains `unavailable`.

## Routing

`EvidenceRouter` evaluates hard gates before any learned score. Feasible candidates are reduced to an SLO-constrained Pareto frontier. An offline ranker can replace the final deterministic score. Contextual UCB is shadow-only and cannot bypass hard gates.

## KV

`KVLayout` fingerprints model identity, tokenizer, geometry, block size, dtype, physical layout and positional encoding. Exact same-engine transfers can be `verified`. Cross-engine transfers require a model-bound converter and remain `experimental`.

The original FusionInfer match/prefetch/wait/get path remains the deep research adapter. The interchange envelope adds key/layout-bound integrity checks without pretending all external engines expose tensor KV.

Official external projects are integrated through their APIs and connectors:
vLLM/SGLang first enter as whole-engine plus scheduler targets, while LMCache,
FlexKV, and Mooncake enter as KV/transport roles. RouteInfra can select these
roles only when their exact model/layout/device combination has an independent
receipt. Cross-engine conversion remains explicitly experimental.

## Persistence and Kubernetes

SQLite is the tested standalone repository. PostgreSQL implements the cluster repository and Redis is restricted to short-lived leases; both still need real service integration evidence. Helm deploys Controller and Agent workloads, while CRDs describe models, deployments, policies and benchmarks. Automatic CRD reconciliation and multi-node GPU evidence remain roadmap gates.
