# Budgeted discovery outside calibration support

The support gate tells us when an old return estimate should not be trusted;
it does not tell us that the challenger is slow. This experiment holds that
gate closed and tests a separate action: spend a small number of measurements
to acquire new evidence against the already-deployed incumbent.

## Frozen design — December 4, 2026

On an RTX 5060 Ti, we reused the row-max binary source and fixed configurations
`(2, 32)` (incumbent) and `(2, 128)` (challenger). The 24 new shapes include 12
near historical positive control 2111 and 12 in a distant contrast region.
All are beyond the previous 10-element calibration support radius. Both
exploration arms get six shape slots, repeated over five timing seeds: fixed
spacing selects every fourth sorted shape, and receipt proximity selects the
six closest to 2111. Neither gets outcome data from the new shape block when
allocating. The no-exploration arm keeps the incumbent everywhere.
This is a matched **short-probe count**, not a matched wall-time cap. The
deliberately enriched block tests local recurrence, not traffic-wide discovery.

Every bought short probe uses two randomized incumbent/challenger pairs. It
requests a 12-pair confirmation only if the smaller short-pair saving over
the expected reuse period covers the measured short wall time and the
extrapolated warm confirmation cost. It switches only if the third-smallest
confirmation saving covers both observed costs. This order statistic is a
conservative rule, not a calibrated confidence bound. Decisions are saved
before an independent 12-pair holdout in a new worker. Scoring uses its
median pair difference; unsuccessful probes and confirmations still cost
their observed wall time, and an adverse realized switch reduces net value.

The two probe stages share a prepared workspace. Charged wall time includes
workspace setup, not process startup, offline calibration, audit-only timing,
or production rollout overhead. All arms are counterfactual replays of the
same acquired receipts. Reuse horizons reuse those receipts rather than
providing independent samples. The primary horizon was 512,000 reuses.

## Results

| Arm at 512k reuses | Short / confirmation / switch | Total charged wall | Mean net / 120 scenarios |
|---|---:|---:|---:|
| Abstain | 0 / 0 / 0 | 0.000 s | 0.00 ms |
| Fixed spacing | 30 / 15 / 15 | 2.362 s | +5.63 ms |
| Historical receipt proximity | 30 / 30 / 30 | 1.592 s | +34.61 ms |

At the primary horizon all accepted switches paid back by held-out point
estimates. Of 70 scenarios with positive headroom after both measured costs,
the proximity arm captured 30 and fixed spacing captured 15. The proximity
arm's paired advantage over abstention was +34.61 ms (descriptive 95%
stratified shape bootstrap +13.28 to +58.38 ms). Its +28.98 ms advantage over
fixed spacing remains inconclusive (−5.82 to +63.92 ms). Both policies
lost money at 128k reuses (−1.94 ms for proximity, −13.91 ms for fixed).
At 256k, they netted +10.67 and −7.03 ms; at 1,024k, +82.48 and +40.09 ms.

The six-slot arms paid different wall costs even before confirmation:
0.542 s vs 1.830 s. Equal slot count does not isolate the value of better
ranking from cheaper state selection. Also, proximity exploited one known
neighborhood; it could not find pockets without a historical anchor.
Next, freeze a latency-derived wall budget and an estimated reuse threshold
before any probe, then transfer to a fresh operator or independent lineage
with an equal-wall control. At minimum report misses when the budget stops
the policy from probing and losses when it spends the budget without deploying.

All 480 short-probe samples, 2,880 confirmation samples and 2,880 holdout
samples passed exact output checks. There were no LLM calls.

## Reproduction

```sh
python scripts/run_cuda_budgeted_discovery.py \
  --output /path/to/fresh-output \
  --previous benchmark_results/cuda-switch-support-coverage-20261204
python scripts/audit_cuda_budgeted_discovery.py /path/to/fresh-output --plot
```

Artifacts: `benchmark_results/cuda-budgeted-discovery-20261204`. `Figure_1`
plots net value versus reuse; `Figure_2` breaks down charged wall time.
