# Dual-oracle scaling experiment: implementation and first runs

This document records the first model-driven RouteInfra experiment for the
v2.0 research question. It is an exploratory, three-seed cohort, not a
confirmatory result.

## Question and experimental arms

The test is whether increasingly informative feedback changes what a local
coding model proposes for a bounded affine scheduling task:

1. `public_only`: public differential-test result and previous action.
2. `public_symbolic`: the same, plus the scoped Z3 schedule-legality result and
   its witness on failure.
3. `dual_oracle`: the same symbolic feedback, plus a compact summary of paired
   hardware timing, its bootstrap interval, and row-major access stride.

All arms use the same model checkpoint, three paired seeds, ten scheduled
proposals per seed, an identical finite action space, the same public and
hidden input manifests, and the same per-call completion-token cap. Invalid
JSON/actions, correctness failures, and proof failures remain in the
scheduled-proposal denominator. Model calls are local to Ollama.

The budget ladder in these runs is **1, 3, 5, 10 candidate proposals per
search run**. Token totals are measured but are not equal across arms: richer
feedback consumes more context tokens. The experiment therefore matches
candidate count and per-call output caps, not total inference tokens, and does
not claim a total-cost-matched causal comparison.

## Workloads and evidence boundary

Two generated C workloads use the same runtime/compiler/harness:

- `pointwise`: an in-place pointwise uint32 update. Its bounded action space is
  intentionally a negative control: the selected tilings/interchanges preserve
  pointwise independence.
- `dependence`: an in-place affine propagation `read a[i,j] → write
  a[i+1,j-1]`. Loop interchange or some tile choices can reverse a loop-carried
  RAW edge.

For each model action, a fixed trusted renderer produces the candidate C and
MLIR artifacts. RouteInfra checks artifact hashes, compiles in bubblewrap,
runs public differential cases, parses the MLIR with `mlir-opt`, generates a
scoped RAW-legality obligation, and invokes Z3. Failed dynamic checks can still
run the symbolic stage in research-diagnostic mode, but such candidates stop
before profiling and can never be promoted. Hidden cases are materialized and
evaluated after all search arms finish.

The proof claim is narrow: Z3 checks RAW schedule legality for the declared
access relation on the finite static domain in the generated MLIR. The
arithmetic correspondence and runtime dimensions are checked with differential
tests. This is not a proof of arbitrary C source equivalence. Hardware
feedback uses paired process-level timings and their confidence interval; no
NCU/PMU hardware counters were collected.

## Initial cohort results (December 3, 2026)

The first model-driven cohort used `qwen2.5-coder:7b`, GCC 13.3.0,
`-O3 -march=native`, an Intel i5-14600K host, and three seeds
`1103, 1301, 1601`. Each workload has 90 scheduled model proposals (3 arms × 3
seeds × 10 proposals).

| Workload / arm | Public-correct proposals / 30 | Scoped symbolic failures / 30 | Hardware profiles | Unique public-passing artifacts audited | Verified-fast runs at budget 10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pointwise / public only | 30 | 0 | 30 | 6 | 0 / 3 |
| Pointwise / public + symbolic | 30 | 0 | 30 | 5 | 0 / 3 |
| Pointwise / dual oracle | 30 | 0 | 30 | 4 | 0 / 3 |
| Dependence / public only | 15 | 15 | 15 | 3 | 0 / 3 |
| Dependence / public + symbolic | 13 | 17 | 13 | 3 | 0 / 3 |
| Dependence / dual oracle | 15 | 15 | 15 | 3 | 0 / 3 |

The pointwise workload supplied no verifier discrimination: every candidate
passed both checks, and all hidden-set verified-fast probabilities remained
zero under the preregistered 1.15× threshold.

On the dependence workload, the model repeatedly proposed a `j → i`
interchange that failed public correctness and produced a scoped Z3
counterexample. Public-only feedback also often led the model back to an
`i → j` schedule on the next proposal. Symbolic feedback did not eliminate
repeated invalid proposals in this small cohort. At budget 10, all three arms
had zero verified-fast runs; selected hidden-set speedups were within about
0.02% of baseline. There is no evidence here that dual-oracle feedback improved
performance or restored a scaling curve.

The first dual-oracle implementation exposed the harness's full raw profile
receipt to the model. This caused a large prompt-token imbalance (about 77k
tokens across the three pointwise runs versus about 9–10k for the other arms,
and about 44k versus 11–13k on the dependence task). Those runs are not
token-cost matched. The runner now sends only a compact measured timing
summary, confidence interval, and explicit “interval overlaps no speedup”
interpretation; full samples and provenance remain in the receipt database.

A compact-feedback rerun used disjoint seeds `2003, 3001, 4001`, the same
dependence task and candidate budget, and CPU affinity pinned to core 2:

| Arm | Public-correct proposals / 30 | Hardware profiles | Prompt + completion tokens | Verified-fast runs at budget 10 |
| --- | ---: | ---: | ---: | ---: |
| Public only | 15 | 15 | 10,512 | 0 / 3 |
| Public + symbolic | 15 | 15 | 12,629 | 0 / 3 |
| Dual oracle, compact diagnostic | 15 | 15 | 16,508 | 0 / 3 |

Compacting removed most of the raw-receipt token overhead, but the arms still
do not have equal total token cost. Candidate counts and output-token caps
match; actual context-token costs are reported, not normalized away. Across
all three arms, the model continued alternating between an invalid `j → i`
schedule and a valid `i → j` schedule after it had already described the
dependence correctly. Seeing pass/fail or a scoped counterexample was not
enough to establish that the model incorporated the evidence into a durable
search policy. No arm found a verified-fast solution.

## Reproduction

Run the current three-seed exploratory cohort:

```bash
taskset -c 2 python -m scripts.run_dual_oracle_scaling \
  benchmark_results/dual-oracle-scaling-dependent-new-run \
  --task-family dependence \
  --seeds 5003,6007,7001 \
  --attempts 10 \
  --budgets 1,3,5,10 \
  --repetitions 8
```

Each run directory contains `protocol.json`, append-only SQLite receipts,
candidate artifacts, `search_attempts.json`, `blind_audit_manifest.json`,
`outcomes.json`, `summary.json`, and a generated Figure 1 plot. Existing
directories are never overwritten.

## Interpretation and next gate

The current result is a useful experiment-harness check and an informative
negative result for these narrow workloads, not evidence for or against the
general v2.0 hypothesis. Each cohort has only three independent search runs
per arm, the action space is small, the model often revisits the same actions,
and the primary threshold is far above the observed effects. Candidate
proposal counts match; total token costs do not. The first cohort also ran with
all allowed CPU cores rather than a pinned core, so its small timing
differences should not be interpreted as kernel improvements.

Before calling Figure 1 confirmatory, the next cohort must:

- use enough independent seeds to estimate run-level success with useful
  uncertainty;
- add more than one independently generated dependence/task family;
- include transformations that can pass the finite public set yet fail the
  held-out audit, without treating hand-authored cheating patches as model
  results;
- report both candidate-budget curves and token/tool/device-cost frontiers;
- retain held-out auditing for every unique selected artifact and preserve
  explicit `UNKNOWN`, unsupported, timeout, and invalid-action outcomes.

Do not infer a positive scaling-collapse or dual-oracle-restoration result from
the current data.
