# Transferring a probability-weighted ranking gate

Buy a probe only if the expected change in confirmation net value exceeds
its expected cost. On the two archived row-maximum runs, group outcomes by
the prior's optimistic rival upside divided by its predicted probe fee:
`<=1`, `(1,3]`, and `>3`. Estimate the fraction of decisions that change and
the signed gain conditional on changing, measured in forecast-fee units.
Their product is the expected gain; losses count and unchanged decisions
contribute zero. Compare it with the observed fee in the same units.
Buckets supported by fewer than two distinct pilot shapes cannot buy.

The archival pilot contains 288 replay rows but only eight shapes, repeated
with new measurements. The model is frozen before collecting transpose
calibration. Transpose calibration supplies shape-local forecasts only;
it does not fit the purchase policy. For six fresh transpose dimensions
and two incumbent configurations, freeze top-two candidates and purchase
decisions before collecting ranking receipts. Freeze confirmation choices
before collecting independent full-menu receipts. Purchased ranking reuses
wall timing; all purchased ranking and confirmation wall time is charged.
Ready-worker startup and historical calibration are outside this marginal
cost comparison.

## December 4, 2026 — RTX 5060 Ti

Pilot buckets changed decisions on 25–32% of replay rows. Their expected
gains were 0.069–0.101 forecast fees, while their observed acquisition
cost averaged 0.581 forecast fees. Thus the learned policy has no buy
region. Independently, every transpose case had zero projected rival
upside, so the optimistic gate also declined every purchase.

| Policy | Purchases per 216 rows | Mean net per row, first / repeat |
|---|---:|---:|
| Prior only | 0 | +415.01 / +420.45 ms |
| Optimistic | 0 | +415.01 / +420.45 ms |
| Expected value | 0 | +415.01 / +420.45 ms |
| Always rank | 216 | +385.37 / +389.39 ms |

The primary paired contrast is zero: the learned model made exactly the same
choices as prior only, and the experiment does not demonstrate that it can
selectively buy useful evidence. Blanket ranking lost 29.65 / 31.06 ms per
row relative to prior only. The rows reuse measurements across horizons
and are not independent workloads.

The complete audit revealed 12 purchases per run that would have beaten
prior only after the acquisition fee, all at dimension 2069. Every one
changed a confirmation to **stop**, not to another candidate. These are
not 12 independent shapes or a usable rule discovered prospectively.
They identify what the current feature omits: the downside of the
incumbent decision may justify measuring the leading candidate even when
the rival cannot win. The next experiment should separate acquisition
for stopping from acquisition for switching, compare a cheaper
one-candidate veto probe with top-two ranking, and ensure both useful and
useless purchases on independent pilot conditions before transfer.

432 ranking samples and 5,184 full-confirmation samples passed exact
output checks across both runs. The 89 CUDA-focused tests passed.

Run `python scripts/run_cuda_rank_value_transfer.py --output <fresh-dir>`.
The two run directories are `benchmark_results/cuda-rank-value-transfer-20261204`
and `benchmark_results/cuda-rank-value-transfer-repeat-20261204`.
