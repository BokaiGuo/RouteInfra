# Row-max probe gate: useful abstention versus missed upside

The prior [support-shift experiment](CUDA_SWITCH_SUPPORT_SHIFT_EXPERIMENT.md)
measured the cost of buying probes in one distant block with no paying
switches under its scoring rule. It could not measure the cost of abstaining.
An input outside the calibration domain is evidence that a prediction is
unsupported, not evidence that an optimization opportunity is absent.

## Frozen test — December 4, 2026

Reused the same RTX 5060 Ti / driver 595.99.02, CUDA row-max source, parent
`(1, 128)`, incumbent `(2, 32)`, rival `(2, 128)`, seven calibration shapes,
`k=3`, strict positive estimated value threshold and radius of 10 elements.
No radius, estimator or threshold was fitted to this run.

| Cohort | New row lengths | Purpose |
|---|---|---|
| In support | 2890, 2894, 2898, 2902, 2906, 2910, 2914, 2918, 2922, 2926 | Measure missed and captured opportunities near known crossover |
| Near outside | 2861, 2865, 2869, 2873, 2941, 2945, 2949, 2953 | Check just beyond the support boundary |
| Far, historical positive neighborhood | 2103, 2107, 2115, 2119 | Look for opportunities in fresh neighbors of the old 2111 positive control |
| Far contrast | 3361, 3461, 3561, 3661 | Contrast with the prior distant block |

Five new seeds and the seven existing reuse horizons give 910 replays per
arm. Test cohorts and purchase plans were frozen before probing, and candidate
choices were frozen before confirmation. The old positive control informed
the choice of neighborhood, not the test labels or policy. This is a
targeted falsification design, not a random sample of deployment shapes.

All arms share the short probe and are charged its resident wall time only
if they buy. The primary endpoint preserves the prior score: difference in
full-confirmation net value relative to the lead, less the probe fee. The
existing candidate-vs-parent rule credits kernel savings only when its
speedup lower bound exceeds 1.02. For a sensitivity check, a separate
randomized direct incumbent/rival campaign substitutes the median within-pair
latency difference for the kernel term, retaining the confirmation-cost
difference and probe fee. It does not impose the parent promotion floor.
The extra sensitivity measurement is audit overhead, not a policy purchase.
Wall costs are marginal resident costs; they do not include calibration,
worker startup, or model calls. There were no LLM calls.

## Results

Primary endpoint, with the old confirmation rule:

| Policy | Bought / 910 | Captured / 160 paying | Mean net ms / scenario |
|---|---:|---:|---:|
| Keep incumbent | 0 | 0 | 0.00 |
| Optimistic gate | 780 | 160 | −20.03 |
| Raw k=3 | 90 | 33 | −0.06 |
| Support-aware k=3 | 50 | 33 | +4.33 |

The support rule removed 40 purchases without losing a captured opportunity
relative to raw k=3. Its paired advantage over raw k=3 was +4.39 ms
(95% descriptive stratified shape-bootstrap interval +3.41 to +5.36);
over no probe it was +4.33 ms (+0.09 to +9.06). These intervals resample
shapes within the four frozen cohorts, not seeds or reuse horizons as
independent workloads, and do not estimate production traffic performance.

The support gate captured **33/68** in-support opportunities under the primary
score and **32/67** by direct pairing. In the far positive neighborhood it
captured **0/92** by the primary score and **0/90** by direct pairing; the
optimistic gate captured 90/90 of those direct-pair opportunities and netted
**+92.01 ms/scenario** there. Raw k=3 also bought zero there. Thus hard support
checking did not *cause* those misses relative to raw k=3; both lacked a
separate path to acquire new evidence. The positive neighborhood's four
shapes all showed positive direct median latency savings in all five seeds.

In the far contrast cohort, 25 scenarios were payable only by direct pairing.
All 25 had both candidates fail the old parent promotion floor. They are
evidence that a switch from the assumed incumbent can be economically
different from promoting a candidate over the original parent—not 25
verified wins under the original deployment contract. The short probe chose
the lead in all 25, even when acquired by the optimistic gate. Because the
sensitivity check changes both the reference measurement and promotion
semantics, the disagreement cannot be attributed to timing drift alone.

All 780 short-probe samples, 6,240 parent-relative confirmation samples and
3,120 direct comparison samples passed exact output checks. All 98 CUDA
targeted tests passed.

## Next experiment

Keep the local return estimate gated. Test a **separate, budgeted discovery
path** using a cheaper direct incumbent/rival comparison on new unsupported
shapes. Compare with hard abstention and equal-cost fixed or random discovery;
freeze spending and acceptance rules before sampling. Score incremental gains
after paying for discovery, full confirmation, and wrong switches. Define
whether the reference is an already deployed incumbent or the original parent
before running—the two policies make different claims.

## Reproduction

```sh
python scripts/run_cuda_switch_support_coverage.py \
  --output /path/to/fresh-dir \
  --legacy benchmark_results/cuda-veto-switch-row-max-20261204 \
  --calibration benchmark_results/cuda-switch-boundary-repeat-20261204
python scripts/audit_cuda_switch_support_coverage.py /path/to/fresh-dir
python scripts/plot_cuda_switch_support_coverage.py /path/to/fresh-dir
```

Run: `benchmark_results/cuda-switch-support-coverage-20261204`.
`Figure_1.png` compares paired net value by cohort;
`Figure_2.png` shows where the opportunity labels agree or disagree.
