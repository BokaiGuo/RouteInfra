# Forecasting the cost of a CUDA confirmation

**Question.** Does accounting for first-request setup improve the forecast
of full confirmation wall time, and does the improvement justify buying
the short measurement?

The experiment reuses the row-sum binary and historical calibration
receipts only after checking the device, driver, and binary fingerprint.
At six new dimensions, for each of three candidates and three schedules,
it measures three short pairs in a ready resident worker with a fresh
workspace. The first pair includes shape preparation, input upload,
and the same checks and kernel launches as later pairs. For a 12-pair
confirmation the two paid forecasts are:

- **Historical ratio:** multiply total short-pair wall time by the median
  historical full-to-short ratio.
- **First pair plus marginal cost:** first pair wall time plus eleven times
  the mean wall time of the next two pairs.

The free baseline uses the nearest calibration confirmation time scaled by
the squared size ratio. All three strategies use the same prior nominee
and prior projected kernel savings; only the cost forecast can change
whether to buy confirmation. Fresh, separately scheduled confirmation
campaigns at the same dimension are collected only after the predictions
and decisions are frozen. The held measurements are independent campaigns,
not different shapes from the acquired short measurements. All net scores
charge short acquisition where used and full confirmation where bought.
Worker startup and historical calibration costs are excluded.

## December 4, 2026 — RTX 5060 Ti

Two runs of the same protocol with fresh CUDA measurements; 54 forecasts
per arm per run. The decision audit has 90 rows per arm, reusing the same
measurements across five reuse horizons.

| Forecast | Mean absolute error, first / repeat | Mean net per decision, first / repeat |
|---|---:|---:|
| Prior only | 3.50 / 3.20 ms | +32.96 / +33.04 ms |
| Historical ratio | 3.06 / 3.08 ms | +21.27 / +21.39 ms |
| First pair plus marginal cost | 0.54 / 0.76 ms | +21.37 / +21.39 ms |

Separating first-pair time reduced average error by 82% and 75% versus the
paid historical ratio. It changed five of 90 replay decisions relative
to the prior-only arm in each run, with a mean confirmation-only savings
difference below 0.003 ms in absolute value. The acquisition itself cost
11.59 / 11.65 ms per decision. In both runs, the free prior missed 3/60
profitable rows; the first-pair estimator missed 4/60. These are held point
estimates, not independent replications across operators or devices.

This supports a better estimator **when short receipts already exist**,
not routinely buying a receipt just to improve the estimate. The next
policy experiment should reuse its wall data when purchasing a probe for
ranking, and retain a no-acquisition arm. Do not enable the cost estimator
as a routing trigger on the strength of forecast error alone.

Both runs passed exact output checks on 648 short and 2,592 full samples
combined. The 81 CUDA-focused tests passed.

Run `python scripts/run_cuda_confirmation_cost.py --output <fresh-dir>`.
The raw receipts, frozen predictions, and replay audits are in
`benchmark_results/cuda-confirmation-cost-20261204` and
`benchmark_results/cuda-confirmation-cost-repeat-20261204`.
