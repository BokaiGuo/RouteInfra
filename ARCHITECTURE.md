# RouteInfra Architecture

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
