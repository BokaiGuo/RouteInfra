# Selective short probes on CUDA row reduction

## Frozen decision rule

An uncertain decision is not automatically worth measuring. For the
candidate nominated by the prior point forecast, buy a short probe only if
the forecast spans zero and an ideal correction could save more than the
estimated price of the short probe:

- If the prior would stop, the correction could recover the upper net
  estimate by buying confirmation.
- If the prior would confirm, the correction could avoid the loss at the
  lower net estimate by stopping.

These are optimistic bounds on what information **could** save, not
expected value of information or calibrated probabilities. The forecast
scales costs and gains by squared dimension and envelopes the calibration
estimates across sizes. It can therefore overstate uncertainty, understate
it at a new shape, or buy evidence that does not resolve what is uncertain.

The CUDA workload is an exact unsigned modular sum of each matrix row.
The parent uses a shared-memory reduction; the three new candidates use
warp shuffles with 32, 128, or 256 threads. Protocol parameters were fixed
before collecting calibration receipts at sizes 641, 1153, and 1793.
At target sizes 513, 1021, 1531, and 2003, cross five reuse horizons with
three paired short schedules. Short probes use target minus two and
three incumbent/candidate pairs. The full-menu held audit uses 12 pairs
at the target, after freezing the decisions. Replay arms see the same
candidate and measurements, pay wall time only for what they would buy, and
charge full confirmation even if the candidate is rejected. A short probe
updates the kernel saving estimate, **not** the full confirmation cost
estimate or the identity of the candidate. Calibration and worker startup
are excluded from the marginal-cost comparison.

## December 4, 2026 results

RTX 5060 Ti; fresh timing receipts in both runs of the unchanged protocol.
Per run there are 20 target/horizon cells and 60 replay rows per arm.
The rows share held measurements: three schedules and five reuse horizons
do not create independent workloads.

| Policy | Short purchases / 60 (both) | Mean net, first / repeat | Missed of 36 profitable rows, first / repeat |
|---|---:|---:|---:|
| Prior only | 0 | +38.36 / +38.49 ms | 6 / 3 |
| Always short | 60 | +27.71 / +27.68 ms | 6 / 3 |
| Selective short | 12 | +36.22 / +36.31 ms | 6 / 3 |

Selective acquisition avoided 80% of the blanket short-probe spend
opportunities, but none of the acquired observations changed its
confirmation decision in either run. Its deficit versus prior-only equals
its short-probe cost. Always-short avoided three unprofitable confirmations
in each run, without covering the cost of all its measurements.

The first run illustrates a different error from stop/confirm uncertainty:
at size 1021 and 24k reuse, the 32-thread nominee lost 1.13 ms while the
128-thread alternative was ahead by 1.20 ms after confirmation. All policies
nominated 32 threads, so a one-candidate observation could not identify
the alternative. This is a small sign/ranking difference, not a robust win
claim. Before buying a measurement, distinguish whether the unresolved
question is confirmation wall cost, candidate ranking, or kernel gain.
Test a cost-matched action that can resolve that specific question and
retain prior-only as the control.

Both runs passed exact output validation on 144 short and 576 full held
samples combined. One 256-thread tail case at size 513 additionally passed
Compute Sanitizer memcheck. The 68 focused Python tests passed.

Reproduce with `python scripts/run_cuda_selective_short_probe.py --output <new-dir>`.
The runs are in `benchmark_results/cuda-selective-short-20261204` and
`benchmark_results/cuda-selective-short-repeat-20261204`. Each includes
the frozen protocol, forecasts, decisions, raw paired timings, and audit.
