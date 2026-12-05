# Resident CUDA probes and deterministic break-even

**Question.** For the same candidate and correctness-checked benchmark, how
much does process residency reduce the cost of buying another observation?
Does a gate using only disjoint calibration data make the right decision to
buy it at a given reuse horizon?

The model proposes one configuration; it cannot approve the probe. The gate
requires projected savings to strictly exceed the calibrated wall cost. The
gain estimate is the smallest savings plug-in across both calibration sizes
and modes, or zero if any paired speedup lower bound fails the existing 1.02×
promotion threshold. This plug-in is not a confidence interval on absolute
savings. The wall estimate is the largest calibration cost for each mode.
The gate uses the same gain estimate across modes. Model latency is logged
separately because it has already been incurred when this gate runs.

The CUDA comparison uses one binary and the same per-size randomized paired
schedule: 12 incumbent/candidate pairs, 16 warm-ups and 128 timed kernel
launches per sample, followed by an exact output check. The resident path
keeps its process, CUDA context, event handles, and same-size buffers/input;
it still clears the output and copies it back for each check. The ready-to-last
response time includes first-request buffer setup; the cold resident wall
additionally includes worker startup and teardown. This is a bundled protocol
comparison, not an isolated estimate of OS process overhead.

```sh
python scripts/run_cuda_resident_probe.py \
  --output benchmark_results/resident-llm-reproduction
python scripts/run_cuda_resident_probe.py --fixed-control \
  --output benchmark_results/resident-fixed-reproduction
pytest -q tests/test_cuda*.py
```

## December 4, 2026 run

One RTX 5060 Ti, two incumbent configurations for uint32 transpose, two
calibration sizes (1013, 1429), two held sizes (1139, 1567), three fixed reuse
horizons (10k, 100k, 1M). The local Qwen model proposed the direct kernel from
both incumbents. A separate fixed-control run proposed the existing padded
32×32 heuristic in both states. All 768 sample runs across the two reported
runs passed exact output checks (384 calibration, 384 held out). The same
held captures are reused to evaluate multiple horizons; horizons are not
independent runs.

| Proposal | Per-sample launch | Already-resident | Cold resident |
|---|---:|---:|---:|
| LLM direct | 3.140 s | 0.213 s | 0.346 s |
| Fixed padded 32×32 | 3.087 s | 0.135 s | 0.266 s |

Cells are medians of four held-size campaign wall measurements. They include
no model time. For the LLM proposals, the gate stopped in every mode and
horizon; the held audit found no promotable candidate. Model calls took about
0.32 s each, which the post-proposal stop cannot recover.

| Fixed-control incumbent | Per-sample launch | Already-resident | Cold resident |
|---|---:|---:|---:|
| Unpadded 32×32 | 460,575 | 22,878 | 42,519 |
| Padded 16×16 | 2,617,737 | 118,519 | 228,653 |

These are minimum projected reuse counts for the padded-32 candidate, not
measured workload reuse. At 100k reuse the first state flips from stop to
probe in both resident modes, with positive held net at both sizes. The
second state shows the cost of conservatism: the already-resident gate stops,
but probing would have netted +0.060 and +0.132 s by held point estimates.
The cold estimate's +0.001 s case is marginal and does not establish a robust
miss.

Artifacts: `benchmark_results/cuda-resident-llm-20261204` and
`benchmark_results/cuda-resident-control-20261204`. `frozen_decisions.json`
is written before held measurements; `summary.json` compares the gate to
probing the same proposal unconditionally. Calibration collection cost is
not amortized here: the gate presumes prior receipts exist. The held audit
executes even the probes the policy declined, solely to estimate the cost of
those decisions. This does not establish savings for new kernels with missing
receipts, performance under concurrent workload, or feedback-driven LLM search.
