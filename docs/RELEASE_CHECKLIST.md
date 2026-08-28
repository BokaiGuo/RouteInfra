# RouteInfra Release Checklist / 发布检查清单

## Before tagging

- [ ] Full local test suite and source compilation pass.
- [ ] `git diff --check` is clean.
- [ ] README, compatibility matrix, changelog, and implementation status agree.
- [ ] No proxy, mock, import check, or synthetic graph is described as production evidence.
- [ ] Every verified plugin/composition has a machine-readable receipt.
- [ ] Failed adapters retain `unavailable` status and failure codes.
- [ ] Model artifacts, tokenizer digests, and benchmark manifests are reproducible.

## Before beta

- [ ] Tiny Llama, Qwen2, and Mixtral checkpoint parity passes.
- [ ] vLLM and SGLang isolated load/generate/cancel/recovery receipts pass.
- [ ] PostgreSQL and Redis restart/recovery tests pass.
- [ ] Same-engine cross-node KV correctness and recovery pass.
- [ ] Kubernetes GPU rolling upgrade and node-loss tests pass.

## Before production

- [ ] Every public combination has an independent receipt bound to the same
  model, device, driver, runtime, plugin, and RouteIR/profile context.
- [ ] All failure paths fail closed and remain auditable in Route Receipts.
- [ ] CI, release artifacts, compatibility matrix, and documentation are
  published together.
