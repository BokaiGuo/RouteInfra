# Reusing wall timing from one CUDA ranking probe

**Question:** Once a ranking probe has been paid for, does its wall timing
improve which full confirmation to buy?

The test fixes the top two candidates using historical calibration only.
At each of eight fresh row-sum dimensions, two randomized triplets measure
the incumbent and both candidates, six checked samples total. Each request
records kernel time and host wall duration. Both ranking arms use exactly
the same kernel measurements, technical promotion rule, candidates, and
acquisition cost. They differ only in how they forecast confirmation cost:

- **Ranking only:** nearest historical cost scaled by squared size ratio.
- **Ranking + wall:** separate the first request's excess host duration
  from the warm duration of that same configuration (clamped at zero).
  Forecast a full confirmation as this shared setup charge once, plus
  twelve times the sum of warm incumbent and candidate durations.
- **Prior only:** use historical gains and costs, with no acquisition.

The rule buys the highest positive projected net among the top two or
stops. Decisions are frozen before independent full-menu confirmations
at the same new dimensions. Scores charge all purchased confirmation and
acquisition wall time, but exclude worker startup and historical calibration.
There is no extra CUDA sample in the wall arm. The forecast is for a
fresh workspace, not for continuing the campaign in the same workspace.

## December 4, 2026 — RTX 5060 Ti

Two runs with fresh physical timings under the same protocol. Each arm has
120 replay rows (eight dimensions, five reuse horizons, three schedules).
Horizons share the measurements and are not independent workloads.

| Policy | Mean net per decision, first / repeat | Missed profitable rows of 84 | Unprofitable confirmations |
|---|---:|---:|---:|
| Prior only | +31.63 / +31.87 ms | 3 / 3 | 9 / 9 |
| Ranking only | +22.61 / +22.58 ms | 0 / 0 | 3 / 3 |
| Ranking + wall | +22.64 / +22.61 ms | 0 / 0 | 0 / 0 |

The full-confirmation cost MAE fell from 2.65 / 2.79 ms to 0.75 /
0.70 ms. The primary paired net contrast, ranking + wall minus ranking
only, was **+0.034 / +0.026 ms per row**. All changed decisions
were stops at one dimension/horizon (449, 8,000 reuses), seen in three
schedules per run. There were no candidate swaps. This is a small
benefit on one condition, not evidence of broad improvement.

Ranking recovered the held opportunities missed by the prior, but buying
it everywhere cost 11.15 / 11.31 ms per row, more than the added benefit.
The next policy experiment should compare selective ranking against prior
only on new workload families, retaining wall reuse once acquisition is
already justified. Do not use reduced forecast error as the purchase rule.

Across both runs, 288 ranking samples and 3,456 full-confirmation samples
passed exact output checks. All 84 CUDA-focused tests passed.

Reproduce with `python scripts/run_cuda_rank_wall_reuse.py --output <fresh-dir>`.
Artifacts: `benchmark_results/cuda-rank-wall-reuse-20261204` and
`benchmark_results/cuda-rank-wall-reuse-repeat-20261204`.
