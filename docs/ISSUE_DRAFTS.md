# Issue Drafts

## 1. Freeze Mainline Positioning

**Title**: Freeze `fusion_infer + preset` as the only mainline narrative

```md
## Summary

Freeze the public project narrative around `fusion_infer` as the only mainline framework and treat the remaining names as presets or compatibility aliases.

## Why Now

The repo already moved in this direction, but docs, CLI and legacy scripts can still drift and reintroduce a multi-engine story.

## Scope

- Align README, architecture doc and preset descriptions.
- Mark legacy framework names as compatibility aliases only.
- Remove ambiguous "independent engine" wording from mainline docs.

## Acceptance Criteria

- [ ] README and architecture doc use the same positioning language.
- [ ] CLI help does not imply a multi-engine product matrix.
- [ ] Preset descriptions match runtime behavior.

## File Scope

- `README.md`
- `ARCHITECTURE.md`
- `routeinfra/core/presets.py`
- `routeinfra/examples/unified_infer.py`
```

## 2. Benchmark Schema v2

**Title**: Introduce benchmark schema v2 with provenance metadata

```md
## Summary

Upgrade benchmark output so every record is traceable via schema version, run id, git metadata and warmup metadata.

## Why Now

The benchmark harness already exists, but results are not yet strong enough to serve as release evidence.

## Scope

- Add `schema_version`.
- Add `run_id`, `generated_at`, `git_commit`, `git_dirty`, `git_branch`.
- Record warmup behavior and shared-prefix metadata.
- Extend suite manifest and summary CSV.

## Acceptance Criteria

- [ ] Each benchmark JSON includes schema v2 provenance fields.
- [ ] Manifest includes suite-level run metadata.
- [ ] Summary CSV includes key provenance columns.
- [ ] Unit tests cover the new output shape.

## File Scope

- `routeinfra/benchmark/harness.py`
- `routeinfra/examples/benchmark.py`
- `tests/`
```

## 3. Add Benchmark Smoke To CI

**Title**: Add benchmark smoke case to CI

```md
## Summary

Add a lightweight synthetic benchmark case to CI so benchmark entry points do not silently regress.

## Why Now

The repo currently validates tests but not the benchmark evidence path.

## Scope

- Add one synthetic benchmark smoke case.
- Archive the output as CI artifact.
- Keep runtime short enough for PR validation.

## Acceptance Criteria

- [ ] CI runs one benchmark smoke case on pull requests.
- [ ] Result artifacts are uploaded.
- [ ] Failure output is visible enough to debug quickly.

## File Scope

- `.github/workflows/ci.yml`
- `routeinfra/examples/benchmark.py`
- `routeinfra/benchmark/harness.py`
```

## 4. Stabilize Config Contract

**Title**: Stabilize config loading and override precedence

```md
## Summary

Turn the current config layer from a transitional skeleton into a stable contract for profiles, env overrides and CLI overrides.

## Why Now

The repo is already using preset-driven execution paths, but config semantics are still under-specified.

## Scope

- Define precedence rules.
- Add explicit validation for required fields.
- Add mainline profiles for `research` and `remote_hybrid`.

## Acceptance Criteria

- [ ] Config precedence is documented and tested.
- [ ] Invalid config fails with actionable errors.
- [ ] Mainline profiles can be loaded without custom patching.

## File Scope

- `routeinfra/core/config.py`
- `routeinfra/core/default.yaml`
- `routeinfra/core/presets.py`
```

## 5. Scheduler v2 Admission Control

**Title**: Upgrade continuous scheduler with token-budget admission control

```md
## Summary

Upgrade the current continuous batching scheduler with token budget, inflight limits and basic fairness controls.

## Why Now

The current scheduler is enough for prototype flow control, but not enough for infra-grade experiments.

## Scope

- Add token budget admission.
- Add max inflight limits.
- Add fairness / priority hooks.

## Acceptance Criteria

- [ ] Scheduler can reject or defer requests based on token budget.
- [ ] Inflight request count is bounded.
- [ ] Tests cover long/short mixed workloads.

## File Scope

- `routeinfra/native/scheduler/continuous_batch.py`
- `routeinfra/native/pipeline/prefill_decode.py`
- `tests/`
```

## 6. Pipeline Metrics Upgrade

**Title**: Expand prefill/decode pipeline telemetry

```md
## Summary

Expose more of the pipeline's internal resource and latency behavior for serving analysis.

## Why Now

Current metrics are useful, but they are not enough to explain performance regressions or scheduler pathologies.

## Scope

- Add prefill/decode token counters.
- Add block allocation and queue metrics.
- Add OOM / fallback / resource pressure counters.

## Acceptance Criteria

- [ ] Request and aggregate metrics include pipeline-specific counters.
- [ ] Benchmark output can distinguish compute regressions from scheduling regressions.
- [ ] Tests validate metric presence on key runtime paths.

## File Scope

- `routeinfra/native/pipeline/prefill_decode.py`
- `routeinfra/core/runtime_metrics.py`
- `routeinfra/core/observability.py`
```

## 7. Harden Hybrid Serving Runtime

**Title**: Harden hybrid serving runtime lifecycle semantics

```md
## Summary

Finish the lifecycle semantics for hybrid serving runtime, including cancel, timeout, reject and failure handling.

## Why Now

The repo already has a serving queue manager and hybrid serving runtime path, so this is the right time to make the behavior explicit and testable.

## Scope

- Normalize finish reasons.
- Improve lifecycle state accounting.
- Add tests for cancel, timeout, reject and failure.

## Acceptance Criteria

- [ ] Hybrid runtime exposes consistent scheduler states.
- [ ] Failure paths are visible in request metrics.
- [ ] Tests cover all lifecycle terminal states.

## File Scope

- `routeinfra/runtime/serving.py`
- `routeinfra/core/engines/fusion_infer.py`
- `tests/test_hybrid_serving_runtime.py`
```

## 8. Add Performance Regression Gate

**Title**: Add performance regression gate for mainline benchmark cases

```md
## Summary

Define a stable benchmark matrix and gate the mainline against unacceptable performance regressions.

## Why Now

Without a regression gate, benchmark output exists but cannot protect the project from drift.

## Scope

- Define a stable case matrix.
- Persist baseline results.
- Add threshold-based regression check.

## Acceptance Criteria

- [ ] Mainline benchmark matrix is documented.
- [ ] A comparison helper exists for current vs baseline results.
- [ ] CI or release workflow can fail on unacceptable regressions.

## File Scope

- `routeinfra/benchmark/harness.py`
- `routeinfra/examples/benchmark.py`
- `.github/workflows/ci.yml`
```

## 9. Add Mock Remote KV Service

**Title**: Add mock remote KV service for hybrid KV integration tests

```md
## Summary

Create a local mock remote KV implementation so hybrid KV integration tests do not depend on external FlexKV.

## Why Now

The current remote KV path still depends too much on stub fallback and is hard to validate in CI.

## Scope

- Add mock remote match/prefetch/wait behavior.
- Support controllable hit/miss/timeout responses.
- Integrate with hybrid KV tests.

## Acceptance Criteria

- [ ] CI can run remote/hybrid integration tests locally.
- [ ] Mock service supports hit, miss and timeout cases.
- [ ] Hybrid runtime tests no longer rely only on stub fallback.

## File Scope

- `routeinfra/fusion_infer/kv_controller/remote_kv.py`
- `tests/`
```

## 10. Define Hybrid KV Contract

**Title**: Define hybrid KV contract for remote-first, local fallback and put-back

```md
## Summary

Write down and enforce the hybrid KV contract so the runtime and benchmark layers agree on the same semantics.

## Why Now

Hybrid KV is the project's main differentiator and should stop being an implicit convention.

## Scope

- Define remote-first behavior.
- Define local fallback behavior.
- Define put-back trigger and second-hit expectations.

## Acceptance Criteria

- [ ] Contract is documented.
- [ ] Runtime behavior matches the contract.
- [ ] Tests cover the contract's main branches.

## File Scope

- `routeinfra/fusion_infer/kv_controller/hybrid.py`
- `routeinfra/fusion_infer/kv_controller/in_memory_cache.py`
- `docs/`
```

## 11. Validate Put-Back And Second-Hit Gain

**Title**: Validate put-back and second-hit local reuse in benchmark cases

```md
## Summary

Add experiments and tests that prove remote hit plus local put-back can improve second-hit behavior.

## Why Now

This is one of the clearest potential differentiators for the project and needs hard evidence.

## Scope

- Add dedicated benchmark cases.
- Measure second-hit gain.
- Export the relevant hit-rate and latency deltas.

## Acceptance Criteria

- [ ] Benchmark cases exist for first-hit and second-hit paths.
- [ ] Output includes remote/local hit and latency deltas.
- [ ] A short report summarizes the result.

## File Scope

- `routeinfra/benchmark/harness.py`
- `routeinfra/examples/benchmark.py`
- `docs/`
```

## 12. Add Fault Injection Benchmark Matrix

**Title**: Add fault injection matrix for hybrid KV benchmarks

```md
## Summary

Add fault injection scenarios so hybrid KV behavior can be measured under remote latency, timeout and partial-hit conditions.

## Why Now

Hybrid KV needs boundary-condition evidence, not just happy-path demos.

## Scope

- Add remote slow / timeout / partial-hit / full-miss cases.
- Record timeout and fallback metrics.
- Fold the matrix into benchmark reports.

## Acceptance Criteria

- [ ] Benchmark CLI can select a fault profile.
- [ ] Results include timeout and fallback counters.
- [ ] Release report explains where hybrid KV is still net-negative.

## File Scope

- `routeinfra/examples/benchmark.py`
- `routeinfra/benchmark/harness.py`
- `routeinfra/fusion_infer/kv_controller/remote_kv.py`
```
