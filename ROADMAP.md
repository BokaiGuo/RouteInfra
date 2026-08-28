# RouteInfra Roadmap

Status labels are evidence states, not project-management estimates.

## Completed in 0.1

- RouteInfra namespace, stable contracts and legacy manifest migration.
- Model artifact gates, executable runtime probes, SQLite state and cluster repository implementations.
- RouteIR FX/export frontend, Torch/Inductor execution, memory planning, cache manifests and kernel autotuning.
- Evidence/SLO/Pareto Router, offline ranker and shadow UCB policy.
- Signed Controller plans, direct SDK-to-Agent path, cold-load single-flight and LRU eviction.
- Exact same-engine KV compatibility and experimental model-bound conversion protocol.
- Preserved FusionInfer KV/scheduler/benchmark research path.
- Layered plugin registry, device snapshots, composition compiler, and
  composition-bound routing receipts.
- Bilingual open-source maintenance surface, compatibility matrix, security
  policy, contributor templates, release checklist, and nightly discovery workflow.

## Required Before 0.1 Beta

- Run Llama, Qwen2 and Mixtral tiny checkpoint logits/token parity.
- Execute vLLM and SGLang model load/generation receipts in isolated images.
- Repair or isolate the TensorRT-LLM ABI and collect real evidence.
- Add PostgreSQL/Redis integration tests and Controller restart recovery.
- Validate Helm on a Kubernetes GPU cluster and implement CRD reconciliation.
- Add cancellation propagation for external streaming requests.
- Implement real vLLM/SGLang + LMCache/FlexKV/Mooncake lifecycle adapters and
  publish one receipt per exact composition.

## Required Before Production Claims

- Multi-node long-running SLO and failure-injection campaign.
- Real same-engine cross-node KV benchmark and corruption recovery.
- Cross-engine KV tensor plugins with per-model output equivalence.
- Broader RouteIR native hotspot coverage and reproducible device receipts.
- Quality drift monitoring for each cross-model route group.
- AuthN/AuthZ, tenant policy, secret rotation and supply-chain review.

Negative evidence remains publishable. A blocked backend is recorded as `unavailable` with its failure code rather than removed from reports.
