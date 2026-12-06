# FreeInference Prefix-Timeline Audit

## Research question and estimand

Before comparing retention policies, establish whether real agentic sessions
provide a useful timing-and-prefix workload at all. This audit measures, for
each adjacent request pair in one session:

- the recorded gap from the previous request's completion to the next request's
  start;
- the exact number of common leading 16-token block IDs between their inputs;
- common-prefix tokens as a share of the next request's tiktoken input length.

The block IDs use `o200k_base`, so the coverage denominator is the sum of the
release's tiktoken role counts, not the provider-reported `prompt_tokens`.
Shared-prefix tokens are capped by both inputs' tiktoken lengths to avoid
counting a partial final block as 16 full tokens.

The next request's `step_trigger` separates tool-triggered from user-triggered
continuations. Session descendants are clustered under their root session for
bootstrap intervals. The audit emits aggregate values only.

This is a prefix-reuse *opportunity* estimate, not a cache-hit estimate. It
does not model finite cache capacity, concurrency pinning, eviction order,
device/host residency, actual transfer, or whether a displaced peer prefix
returns before a target resumes. A shared block ID is not evidence that a
particular serving engine retained or reused that block.

## Data and reproducibility

Dataset: `harvardMadsys/freeinference_agentic_trace`, CC BY 4.0. The checked
pilot uses repository revision
`8e19f778bea4574b727df4f3b6f3faf598fa3dd4` and two separate weeks:
`2026-05-17_2026-05-23` and `2026-06-07_2026-06-13`. Both downloaded releases
passed their `manifest.json` and `tables.json` file-hash checks.

The upstream cache simulator was rerun on both weeks with one process. For
each week, its `tallies.parquet`, `totals.parquet`, and
`request_misses.parquet` matched the repository's committed simulation
artifacts (floating-point tallies within `rtol=1e-12`, `atol=1e-9`; the other
two tables exactly). Each downloaded manifest SHA-256 matched the SHA recorded
beside those artifacts. This validates the upstream replay path on both weeks;
its TTL/session-signal simulation is not a finite-capacity LRU replay.

Run the RouteInfra timeline audit after downloading the selected week's tables
using the upstream release downloader:

```bash
python scripts/audit_freeinference_prefix_timeline.py \
  --release-dir /path/to/freeinference/data/v1/release \
  --week 2026-05-17_2026-05-23 \
  --source-revision 8e19f778bea4574b727df4f3b6f3faf598fa3dd4 \
  --output benchmark_results/freeinference-prefix-timeline-v1/summary.json
```

The emitted receipt pins the revision, manifest and table hashes, bootstrap
seed, and inferential limits. No prompts, block IDs, session IDs, or user IDs
are copied into the receipt.

## Pilot result

The two weeks contain 17,597 requests, 205 sessions, and 186 root-workflow
clusters (19 nested sessions). There are 16,375 tool-triggered adjacent
transitions and 1,017 user-triggered transitions. The weeks remain separate
below; they are not pooled as if one week were interchangeable with another.

| Week | Root workflows | Tool transitions | Tool gap median / P90 | Tool gaps ≤1 s | Median shared prefix | Prefix token coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2026-05-17–23 | 106 | 9,953 | 3.409 s / 30.481 s | 24.3% (workflow-bootstrap 95% CI 14.0%–33.2%) | 5,473 blocks / 87,568 tokens | 90.9% |
| 2026-06-07–13 | 80 | 6,422 | 1.057 s / 14.892 s | 48.3% (workflow-bootstrap 95% CI 33.0%–58.7%) | 6,299 blocks / 100,776 tokens | 99.0% |

In week one, P99 tool gap is `295,222 ms`; only `0.040%` of tool
transitions have no common leading block (workflow-bootstrap 95% CI for a
nonzero shared-prefix fraction: `99.90%–99.99%`). In week two, every observed
tool transition has a nonzero common prefix; the one-week bootstrap interval
is degenerate at 100%, so it should not be interpreted as proof of universal
reuse.

For user-triggered continuations in week one, the gap median is `174,984 ms`;
median shared prefix is `2,611` blocks (`41,768` tokens), with `74.2%`
common-prefix token coverage. Week two is analyzed separately in its machine
receipt. The difference between weeks is itself important: short continuation
timing is workload-dependent, despite high prefix overlap in both.

The local pinned Edge Agentic smoke had much shorter recorded tool waits, but
it was one workflow repeated four times. FreeInference adds hundreds of
root-workflow clusters over two weeks and token-aligned prefix identities, so
it is a stronger source for workload calibration. Two weeks still cannot
justify a production retention threshold or represent the full 16-week release.

## Next experiment

The data passes the workload-relevance gate: tool continuations commonly have
large identical prefixes, with a measurable distribution of reuse gaps. The
next falsifiable step is a **capacity-sensitivity replay**, not an LLM planner
comparison:

1. freeze request chronology and root-workflow grouping;
2. replay several explicit cache capacities and a named replacement policy;
3. separately count target-prefix misses and peer blocks evicted then revisited
   before the target's next continuation;
4. compare the model-derived replay against the upstream TTL/session-signal
   baseline, without calling either actual engine evidence;
5. only then choose a small set of profitable and unprofitable states for
   SGLang live confirmation with observed cache-hit and transfer counters.

Because the public release stores week-local block IDs and not actual KV
residency or eviction events, the capacity replay must be labeled as a model.
SGLang execution receipts remain the gate for claims about real cache hits,
readbacks, latency, or deployment benefit.
