# GitHub Milestones And Issues Template

## Suggested Labels

```text
area:core
area:runtime
area:kv
area:benchmark
area:docs
type:feature
type:refactor
type:test
priority:P0
priority:P1
priority:P2
```

## Milestone Template

```md
Title: <Milestone Name>

Goal
- <one-sentence goal>

Scope
- <scope item 1>
- <scope item 2>
- <scope item 3>

Exit Criteria
- <measurable condition 1>
- <measurable condition 2>
- <measurable condition 3>

Out Of Scope
- <explicit non-goal 1>
- <explicit non-goal 2>
```

## Milestone Drafts

### M1: Mainline Freeze And Evidence Chain

```md
Title: M1 - Mainline Freeze And Evidence Chain

Goal
- Freeze project positioning and make benchmark evidence reproducible.

Scope
- Freeze `fusion_infer + preset` as the only mainline narrative.
- Introduce benchmark schema v2 and provenance metadata.
- Add benchmark smoke coverage in CI.
- Stabilize config and dev dependency contracts.

Exit Criteria
- Benchmark results contain schema version, run id, git commit and warmup metadata.
- CI runs unit tests and at least one benchmark smoke case.
- README, architecture doc and CLI help agree on project positioning.

Out Of Scope
- Production multi-tenant serving features.
- New engine families or new backend integrations.
```

### M2: Serving Primitive Hardening

```md
Title: M2 - Serving Primitive Hardening

Goal
- Make the serving primitive measurable and controllable enough for infra experiments.

Scope
- Upgrade scheduler admission control.
- Expand request-level telemetry and failure semantics.
- Harden hybrid serving runtime lifecycle behavior.
- Add performance regression gates.

Exit Criteria
- Scheduler supports token budget and inflight limits.
- Request metrics cover reject, cancel, timeout and failure paths.
- A stable performance matrix exists for regression checks.

Out Of Scope
- Full production API gateway or auth system.
- Distributed cluster scheduler redesign.
```

### M3: Hybrid KV Closure

```md
Title: M3 - Hybrid KV Closure

Goal
- Turn hybrid KV from an interface wedge into a measurable closed-loop capability.

Scope
- Add mock remote KV service.
- Define hybrid contract and fallback semantics.
- Validate put-back and second-hit reuse.
- Add fault injection benchmark matrix.

Exit Criteria
- CI can run hybrid KV integration tests without external FlexKV.
- Benchmark report explains when hybrid KV helps and when it does not.
- Remote/local hit and timeout metrics are exported consistently.

Out Of Scope
- Full distributed serving control plane.
- General-purpose KV backend marketplace.
```

## Issue Template

```md
## Summary

<what this issue changes and why>

## Why Now

<why this belongs in the current milestone>

## Scope

- <scope item 1>
- <scope item 2>
- <scope item 3>

## Acceptance Criteria

- [ ] <criterion 1>
- [ ] <criterion 2>
- [ ] <criterion 3>

## File Scope

- `<path 1>`
- `<path 2>`

## Notes

<constraints / compatibility / non-goals>
```
