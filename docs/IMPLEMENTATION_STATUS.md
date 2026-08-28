# RouteInfra Implementation Status

Snapshot: 2026-08-29

This document separates implemented code from evidence-backed capability. A feature is
`verified` only when its relevant tests or real execution receipts pass. Source presence,
package importability, proxy measurements, and mock responses are not verification.

## Verified In This Workspace

| Surface | Evidence boundary |
| --- | --- |
| Public contracts and receipts | Serialization, expiry, privacy, failure codes, and exact identity are covered by tests. |
| Evidence Router | Hard gates, Pareto filtering, deterministic ranking, quality gates, no-feasible-plan failures, and shadow-only bandit behavior are covered by tests. |
| Controller/Agent protocol | Signed short-lived plans, node binding, direct Agent execution, heartbeats, leases, cold-load single-flight, and safe LRU eviction are covered in process. |
| SQLite state | Model, capability, quality, and route receipt persistence are covered by tests. |
| RouteIR core | FX/export graph capture, SSA validation, generic Torch execution, DCE, memory planning, cache manifests, kernel autotune contracts, and reusable logits/greedy-token parity reports are covered on synthetic tiny decoder graphs. |
| FusionInfer research backend | Scheduler, paged/radix/hybrid KV, telemetry, benchmark schema, and existing research tests remain executable under `routeinfra`. |
| Same-engine KV contract | Exact layout fingerprints, payload checksums, hit/reject behavior, and recursive device/dtype restoration are covered by tests. |
| Plugin/device/composition contracts | Entry-point discovery, device snapshots, structured plugin probes, role-aware composition receipts, and Agent-side device binding checks are covered by tests. |
| Packaging | The `routeinfra` wheel and editable install build successfully; the old Python namespace is absent. |

The current full local suite passes with `164 passed`. Python source compilation also
passes for `routeinfra`, `tests`, `scripts`, and `examples`.

## Device-Specific Evidence

| Capability | Current receipt |
| --- | --- |
| FusionInfer command path | Executable on the current host. |
| vLLM local execution probe | Model load and readiness passed on the RTX 5060 Ti, but generation was rejected by vLLM FlexAttention/Inductor for `head_dim=8`; receipt is `unavailable` with `operator_unsupported`. |
| SGLang command path | Executable on the current host; model load/generation receipt is still required. |
| Ollama | Executable, version 0.20.6; a model-specific load/generation receipt is still required. |
| TensorRT-LLM | `unavailable`: current installation fails with a PyTorch/CUDA ABI undefined-symbol error. |
| RMSNorm autotune | Torch and Triton candidates passed numerical validation on the local RTX 5060 Ti; Triton won this local receipt. This is not portable performance evidence. |

## Experimental Or Partially Validated

| Surface | Missing evidence or implementation |
| --- | --- |
| Released-model RouteIR frontends | Llama, Qwen2, and Mixtral architecture contracts exist, but checkpoint-level prefill/decode logits and greedy-token parity are not yet complete. |
| Native operator routing | Kernel registry and autotuning exist, but broad attention/GEMM/RoPE/norm/MoE/sampling/paged-KV lowering coverage and per-profile automatic dispatch are incomplete. |
| External engine adapters | Lifecycle, streaming transport, timeout, and health-check machinery exist; isolated real-model load, cancellation, OOM, crash recovery, and version matrices still need execution receipts. |
| External KV/transport adapters | Versioned manifests, role declarations, protocol requirements, discovery, explicit connector factories, and fail-closed lifecycle extension points exist; real LMCache/FlexKV/Mooncake connector load/transfer receipts are pending. |
| PostgreSQL and Redis | Implementations exist; live integration, restart, contention, and lease-recovery tests are pending. |
| Cross-node KV | The exact compatibility and transport contract is implemented; a real multi-node same-engine transfer benchmark is pending. |
| Cross-engine KV | Converter registration is deliberately `experimental`; no external engine tensor plugin is production-verified. |
| Kubernetes | Helm templates and four CRDs are present; reconciliation, rolling-upgrade, lost-node, and GPU-cluster validation remain pending. |
| Offline learning | Linear receipt ranker and shadow UCB policy exist; dataset-size, drift, rollback, and human promotion gates need operational evidence. |

## Environment-Blocked Checks

- Docker image validation reached Dockerfile parsing but the configured USTC registry
  mirror could not be resolved from this environment.
- `helm` and `kubectl` are not installed, so the chart and CRDs were YAML-parsed but not
  rendered or applied to a cluster.
- The full historical tree still has pre-existing flake8 findings. The RouteInfra
  contract, plugin, composition, Agent, Controller, and receipt files are covered by
  the CI lint subset; runtime tests and compilation pass for the full tree.
- The local DeepSeek snapshot is incomplete and is intentionally rejected as an executable
  model artifact. `.ci_tiny_model` passes the artifact integrity gate.
- The current host exposes CUDA through PyTorch. The doctor reports installed package/command
  state only; it does not promote vLLM, SGLang, LMCache, FlexKV, or Mooncake to verified without
  exact model-level execution and an independent composition receipt.

## Preserved Research Compatibility

Historical benchmark artifacts are immutable and therefore retain their original
`aiframework` absolute paths. The implementation now lives under `routeinfra`, while the
FusionInfer KV, scheduler, benchmark, observability, and evidence protocols remain available.
Old YAML and CLI semantics are translated by `routeinfra-migrate`; the old Python import
namespace is intentionally not provided.

See `ROADMAP.md` for the gates required before beta and production claims.
