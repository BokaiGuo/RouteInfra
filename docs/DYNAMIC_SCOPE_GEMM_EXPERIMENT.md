# Dynamic-scope GEMM experiments

**Run date:** 2026-12-03
**Status:** local mechanism pilot plus a disjoint-seed replication; not a general
claim about dynamic scope or HPC code evolution.

## First-principles question

The system should not reward a model for describing a plausible optimization.
The causal endpoint is whether a fixed-budget search produces a candidate that:

1. changes only the region its transition contract permits;
2. contains the intended transformation in the realized source;
3. passes exact-output checks on public and fresh inputs; and
4. has a measured lower 95% paired-bootstrap speedup bound above `1.15`.

The affine/Z3 prototype is deliberately excluded from these endpoints. Its
current obligation establishes legality of a declared schedule for a restricted
RAW dependence; it does not establish that the compiled candidate implements
that schedule or is equivalent to a baseline.

## Task and protocol

The task is a single-threaded row-major `uint32` GEMM starting from the local
accumulator implementation in `examples/performance_evolution/gemm/`. Search
correctness compares every output byte with a trusted reference. Search and
holdout inputs are separate; timing always runs the same amount of work on both
sides.

The model was `qwen2.5-coder:7b`, digest
`dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364`.
Compilation used GCC 13.3.0 with `-std=c11 -O3 -march=native`, pinned to CPU 2.
Every arm received two generations per seed, temperature 0.4, a 768-token
completion cap, the same parent, and matched model RNG seeds.

The transition contract compares the complete parent/child source and parses C
before any candidate execution. `narrow` permits only replacement of the
multiplication RHS; `wide` permits changes inside the GEMM function body. A
separate recognizer checks the actual source for outer `ii`/`jj` tiles, bounded
inner `i`/`j` loops, the reduction loop, and the GEMM accesses. It supports
positive constant increments expressed literally or by a local constant, and
optional `k` blocking. A candidate failing this recognizer is not attributed to
the tiling mechanism.

The first eight-seed pilot compared:

- `fixed_narrow`: two narrow proposals;
- `fixed_wide`: two wide proposals;
- `dynamic`: begin narrow; widen after a rejected, unchanged, incorrect, or
  non-improving transition.

Because the pilot suggested one dynamic success, the disjoint 16-seed
confirmation compared only `dynamic` with `fixed_wide`. Each confirmation arm
still received exactly two generations per seed. The dynamic controller used
the same preregistered transition rule. No seed was reused from the pilot.

## Results

### Eight-seed pilot

There were 48 scheduled generations across the three arms.

| Arm | Scope-admitted proposals | Actual source tiles (reanalysis) | Holdout verified-fast |
| --- | ---: | ---: | ---: |
| Fixed narrow | 0/16 | 14/16 attempted sources contained cross-scope tiles | 0/8 |
| Fixed wide | 16/16 | 15/16 | 0/8 |
| Dynamic | 8/16 | 16/16 attempted sources contained tiles; the first narrow transition was rejected in every lineage | 1/8 |

The one dynamic holdout success was seed `701`. The selected candidate
(`sha256:ccaf48feb8aff195231153b7e6e7df57f66f7bbe7efe79d6fb54927325b58dbb`)
used `ii/jj/kk` blocking with a constant tile size of 16 and accumulated each
`k` tile into the existing output value. It passed exact-output checks and
measured `1.2306x` on fresh dimensions; the paired-bootstrap 95% CI was
`[1.2279x, 1.2312x]`. The matching fixed-wide lineage selected a roughly neutral
candidate; its second proposal failed correctness because it overwrote rather
than accumulated the partial `k` tiles.

An initial source recognizer did not accept symbolic constant tile sizes or
`k`-blocking, so the immutable run's first `explicit_ij_tiling` fields are
stale. `audit_dynamic_scope_trial.py` re-read the exact digest-bound sources
and produced `tile_attribution_reanalysis.json`; the original receipts were
not modified. The reanalysis recognizes the successful seed-701 program as
tiling.

### Disjoint 16-seed confirmation

There were 64 scheduled generations. Both arms produced recognizable tiled
sources frequently, but this did not translate into a heldout performance win.

| Arm | Scheduled proposals | Scope admitted | Publicly eligible | Selected artifacts containing tiles | Heldout verified-fast |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed wide | 32 | 32 | 27 | 16/16 lineages | 0/16 |
| Dynamic | 32 | 16 | 15 | 15/16 lineages | 0/16 |

All heldout speedup intervals were close to `1.0x`; the largest upper bound was
`1.00046x`, far below the preregistered `1.15x` lower-bound threshold. Each arm
had only nine unique selected artifacts among 16 lineages, so lineages are not
16 independent code outcomes. This run is therefore reported as a mechanism
replication, not a high-powered estimate of a population effect.

## Interpretation

The pilot success did not replicate. On this single task and under this policy,
the experiments do **not** support the claim that reactive narrow-to-wide
scope expansion improves correct-and-fast yield over fixed-wide scope.
The confirmation has zero heldout verified-fast outcomes in both arms.

Two intermediate findings are still useful:

1. Prompted scope is not realized scope. The model often generated loop tiling
   while only the RHS was permitted. The byte-preserving contract rejected
   these transitions before compilation, so a requested boundary cannot be
   treated as an observed boundary.
2. Tiling syntax is not a performance result. Nearly all selected confirmation
   candidates contained explicit tiling, yet fresh-input timings remained
   statistically indistinguishable from the parent under the preregistered
   threshold.

The experiment's narrow region was intentionally incompatible with the stated
tiling objective. A policy that always starts there spends half of its proposal
budget on transitions that cannot be admitted. This is a poor candidate policy,
not evidence that adaptive scope is generally ineffective. Conversely, a
single positive pilot seed is not evidence of a general dynamic-scope benefit.

### Receipt integrity note

In runs `dynamic-scope-03` and `dynamic-scope-04`, the top-level
`results.json.protocol_digest` field was populated from the parent-source digest
instead of the protocol-file digest. The run files are retained unchanged.
For those runs, use the SHA-256 of `protocol.json` and the matching
`experiments.manifest_digest` in `receipts.sqlite3` as the authoritative
protocol identity; do not use `results.json.protocol_digest`. New runs compute
the protocol digest from the serialized protocol file.

## Next experiment

The next scientifically useful experiment is not another seed sweep on this
one transformation. It is a multi-task boundary benchmark with heterogeneous,
pre-annotated structural dependencies:

- local expression rewrite, where an RHS scope is sufficient;
- loop-local transformation, where one loop region is sufficient; and
- dependency-spanning transformation, where a loop-nest or function-body
  scope is necessary.

Compare fixed-narrow, fixed-wide, and a dynamic controller that selects the
smallest scope covering the proposed operator's dependency cone **before**
generation, then checks the realized diff afterward. Keep total model calls,
token caps, evaluator, and profile budget equal. Primary outcome should be
heldout verified-fast programs per scheduled attempt; additionally report
scope-rejection rate, exact tile/operator attribution, correctness failures,
latency, LLM tokens, and evaluation cost. Split by task family and source
lineage, not by candidate, to prevent near-duplicate leakage.

This tests the actual DyScope mechanism—state-dependent boundary selection on a
heterogeneous scope graph—rather than the weaker heuristic “retry wide after a
failed narrow patch.”

## Reproduction

Pilot and confirmation outputs are kept separately:

- `benchmark_results/dynamic-scope-03/`
- `benchmark_results/dynamic-scope-04/`

The first pilot attempt at `benchmark_results/dynamic-scope-02/` is retained
for engineering provenance but excluded from the study: it stopped on a
SQLite experiment-id foreign-key mismatch before all trials ran.

Re-run the pilot with:

```bash
taskset -c 2 python -m scripts.evolve_dynamic_scope_trial benchmark_results/dynamic-scope-new
```

Re-run the disjoint-seed comparison with:

```bash
taskset -c 2 python -m scripts.evolve_dynamic_scope_trial benchmark_results/dynamic-scope-confirmation-new --confirmatory
```

Recompute source attribution without changing the measurement receipts:

```bash
python -m scripts.audit_dynamic_scope_trial benchmark_results/dynamic-scope-04
```
