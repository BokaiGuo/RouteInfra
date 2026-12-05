# Row-max switch gate under shape-support shift

## Question and first-principles rationale

A local value estimate is only useful when its calibration examples are
relevant to the request being decided. The previous experiment trained a
`k=3` nearest-shape estimator on seven tightly grouped lengths (2,887–2,927)
and tested it on interleaved lengths from the same neighborhood. Its next
failure mode was therefore extrapolation: does the estimator keep purchasing
probes after the workload leaves the region represented by calibration data?

The test uses a contiguous, nonadjacent holdout block. The support radius was
set before any holdout measurement: for each calibration shape, find its
nearest *other* calibration shape, then use the maximum of those leave-one-
shape-out distances. The resulting radius is 10 elements. A new shape is
supported only if its distance to any calibration shape is at most 10.
No holdout outcomes were used to select `k`, radius, threshold or candidates.

## Frozen protocol

- GPU: NVIDIA GeForce RTX 5060 Ti, driver 595.99.02, PCI bus
  `00000000:01:00.0`; CUDA target `sm_120`.
- Operator and source: the existing parameterized row-max kernel in
  `examples/performance_evolution/row_sum_probe.cu`, exact output validation.
- Calibration shapes: 2,887, 2,893, 2,897, 2,903, 2,909, 2,917, 2,927.
- New holdout block: 3,407, 3,499, 3,581, 3,671, 3,761, 3,851, 3,943.
  These shapes do not occur in the prior CUDA protocol shape lists inspected
  before the run. Their nearest calibration shape is more than 480 elements
  away, so all lie outside the frozen radius.
- Reuse horizons: 8,000 through 1,024,000; five new seeds; fixed lead/rival
  candidates `(2, 32)` and `(2, 128)`.
- Policies: no probe; prior optimistic interval gate; raw k=3 estimated-EV
  gate without support checking; and the same EV gate with support abstention.
- The short measurement is acquired for every shape/seed to enable paired
  counterfactual scoring. A policy is charged the measured acquisition wall
  cost only when its frozen decision buys. Candidate selection is frozen before
  independent full confirmations.
- Primary result: paired net value relative to the measured lead, subtracting
  the acquisition cost for bought probes. Distinct shapes, not the 245 repeated
  shape × horizon × seed rows, are the bootstrap clusters.

The estimator is a transfer rule over measured outcomes from nearby shapes,
not a calibrated probability model. This experiment tests out-of-support
behavior, not whether it has learned a causal model of kernel performance.

## Results

| Policy | Probe purchases / 245 decisions | Paying opportunities captured | False purchases | Mean net value |
|---|---:|---:|---:|---:|
| No probe | 0 | 0 / 0 | 0 | 0.00 ms |
| Optimistic interval gate | 210 | 0 / 0 | 210 | −128.47 ms |
| Raw k=3 EV extrapolation | 35 | 0 / 0 | 35 | −21.41 ms |
| Support-aware k=3 EV gate | 0 | 0 / 0 | 0 | 0.00 ms |

There were no paying switch opportunities in the tested shape/seed/horizon
scenarios: none of the measured rival improvements over the lead exceeded the
short-probe acquisition cost. The raw estimator still forecast positive value
for one horizon on each of the seven holdout shapes; because the nearest
training neighbors are the same upper-boundary shapes for every holdout
length, its extrapolated prediction does not meaningfully respond to increasing
distance. Those 35 purchases all lost their acquisition cost.

The support-aware rule abstained on every holdout decision and therefore
matched the no-probe baseline exactly. Its paired mean advantage over raw
extrapolation was **+21.41 ms per scenario** (shape-cluster bootstrap 95%
interval **+19.90 to +22.90 ms**); over the optimistic gate it was **+128.47
ms** (**+119.72 to +137.42 ms**). These intervals resample only seven shape
clusters and should be read as descriptive evidence on this workload block,
not broad population guarantees.

All 210 short-probe samples and 1,680 independent confirmation samples passed
exact output validation. The holdout does **not** establish that the support
rule earns positive value: there were no paying opportunities to capture, and
the supported policy simply abstained. Nor does one distant block establish a
well-calibrated support metric. It does falsify unguarded nearest-neighbor
extrapolation as a safe purchasing rule for this tested shift.

## Artifacts and reproduction

Run artifacts are in
`benchmark_results/cuda-switch-support-shift-20261204/`. The archive separates
the frozen protocol/plans, shared short probes, frozen decisions, independent
confirmations, and per-scenario audit.

```sh
PYTHONPATH=scripts python scripts/run_cuda_switch_support_shift.py \
  --output benchmark_results/cuda-switch-support-shift-20261204 \
  --legacy benchmark_results/cuda-veto-switch-row-max-20261204 \
  --calibration benchmark_results/cuda-switch-boundary-repeat-20261204

python scripts/audit_cuda_switch_support_shift.py \
  benchmark_results/cuda-switch-support-shift-20261204/audit.json
```

The next experiment should not tune the radius on this holdout. It should
collect a preregistered set of new workloads both near and far from calibration
support, including independently confirmed paying and non-paying opportunities.
That is needed to measure useful abstention coverage and net value, rather than
only safe rejection under one out-of-domain block.
