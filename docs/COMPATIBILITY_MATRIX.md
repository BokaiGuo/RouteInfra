# RouteInfra Compatibility Matrix / 兼容性矩阵

This matrix is a routing policy surface, not a promise that an upstream package
is production-ready. `executable` means a command/package probe passed;
`verified` requires an independent real model load, generation, and composition
receipt on the named device and software versions.

## Component roles

| Component | RouteInfra role(s) | Integration boundary | Current local state |
| --- | --- | --- | --- |
| FusionInfer | engine, scheduler, kv_store | in-process native adapter | verified by existing research tests; released-model evidence remains a gate |
| vLLM | engine, scheduler | OpenAI server and vLLM connector | executable; local tiny-model receipt unavailable (`operator_unsupported`, FlexAttention `head_dim=8`); broader matrix pending |
| SGLang | engine, scheduler | server API and connector | executable probe; model/composition receipt pending |
| LMCache | kv_store | KV layer, serde, storage/transport connector | manifest/discovery foundation; exact combinations pending |
| FlexKV | kv_store, kv_transport | vLLM/SGLang connector and tiered KV transport; explicit `flexkv_connector_factory` | real endpoint factory wired; exact composition receipts pending |
| Mooncake | kv_store, kv_transport | Transfer Engine and Store | manifest/discovery foundation; exact combinations pending |
| Torch / Inductor | kernel_provider | RouteIR lowering fallback | synthetic graph and hotspot contracts tested |
| Triton / CUDA kernels | kernel_provider | RouteIR native lowering | experimental and device-specific |

## Device backends

| Device | Snapshot schema | Plugin discovery | Production evidence |
| --- | --- | --- | --- |
| CUDA | implemented | implemented | pending exact model/runtime matrix |
| ROCm | implemented when visible through PyTorch | implemented | pending independent receipts |
| Ascend | structured fallback when `torch_npu` is present | implemented | pending independent receipts |
| CPU | implemented | implemented | baseline only; not evidence for accelerators |

## Allowed claims today

- RouteInfra can discover installed components and report structured failures.
- RouteInfra can compile role-aware compositions from verified candidate receipts.
- The router refuses missing, stale, mismatched, or unverified composition evidence.
- FusionInfer, KV, scheduler, benchmark, and evidence research surfaces remain
  first-class and continue to be tested under the `routeinfra` namespace.

The following combinations stay `experimental` or `unavailable` until the
real-evidence matrix is executed: vLLM/SGLang with LMCache, FlexKV, or Mooncake;
cross-node KV; cross-engine KV conversion; and non-CUDA accelerator claims.

## Evidence identity

Every promoted receipt must bind:

`model revision + tokenizer + dtype/quantization + KV layout + runtime/plugin
versions + driver + device fingerprint + topology + execution profile`.

See [Evidence Contract](EVIDENCE_CONTRACT.md), [Plugin Protocol](PLUGIN_PROTOCOL.md),
and [Roadmap](../ROADMAP.md) for the promotion gates.
