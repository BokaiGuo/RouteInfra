# When is a ranking probe worth buying?

Test whether a rival candidate can change the best purchase decision
enough to repay a probe. Use a new exact `uint32` row-maximum workload,
reusing the CUDA worker, shared-memory parent and shuffle launch menu
from row sum, but with a maximum reduction and independent CPU reference.

At each new shape and reuse horizon, select the top two by historical
point estimates. Buy six ranking samples only if the rival's optimistic
net minus the prior action's nonnegative forecast floor strictly exceeds
the larger of the two short-cost forecasts. These envelopes are heuristics,
not calibrated probabilities or formal bounds. Changes merely to the
leader's absolute payoff do not enter this trigger.

Compare prior only, selective rank, and always rank. The two ranking arms
share the receipt and use its wall timestamps to estimate the cost of a
fresh-workspace full confirmation. Each arm pays the measured wall cost of
any acquired ranking and any purchased confirmation. Worker startup and
historical calibration are excluded. Protocol parameters precede calibration,
purchase plans precede ranking measurements, and confirmation decisions
precede independent 12-pair full-menu measurements. Confirmations use the
same target shapes but fresh campaigns. Physical measurements for all arms
are collected for audit; purchase counts are counterfactual decision rows.

## December 4, 2026 — RTX 5060 Ti

Two runs of the same protocol with fresh calibration and measurements.
Each arm has 144 replay rows: eight target shapes, six reuse horizons,
and three schedules. Horizons share receipts and are not independent trials.

| Policy | Purchases / 144, first / repeat | Missed of 99 profitable rows | Mean net per row |
|---|---:|---:|---:|
| Prior only | 0 / 0 | 3 / 3 | +58.32 / +58.35 ms |
| Selective rank | 96 / 96 | 0 / 0 | +54.57 / +54.41 ms |
| Always rank | 144 / 144 | 0 / 1 | +52.35 / +52.11 ms |

Selective rank changed 24 decisions per run, including 18 swaps between
two candidates that the policies chose to confirm. Averaged over all replay
rows, better confirmation decisions added 2.93 / 2.87 ms *before* acquisition,
against acquisition costs of 6.68 / 6.81 ms, for the primary paired contrast
of −3.75 / −3.94 ms versus prior only. Only 9 / 10 of the 96 purchases
beat prior only after the actual acquisition fee. This tests transfer to a
different reduction operator on one GPU, not to unrelated workload families.

The optimistic envelope answers whether a favorable outcome could pay,
not how often a six-sample receipt will produce a decision that pays.
The next useful test is to fit a probability-weighted net-value rule on
independent pilot states, then freeze and validate it on a different
workload family. Retain both the optimistic gate and prior only as controls.

Both runs passed exact output checks on 288 ranking and 3,456 confirmation
samples combined. Compute Sanitizer memcheck found no errors in the
256-thread configuration at size 383. The 87 CUDA-focused tests passed.

Reproduce with `python scripts/run_cuda_selective_rank.py --output <fresh-dir>`.
Artifacts are in `benchmark_results/cuda-selective-rank-20261204` and
`benchmark_results/cuda-selective-rank-repeat-20261204`.
