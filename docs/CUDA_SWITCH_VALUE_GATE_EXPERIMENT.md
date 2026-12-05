# Calibrated value-of-information gate for row-max switching

## Decision question

The probe's purchase decision must be made before observing its result. For a
candidate probe, the relevant quantity is its expected incremental net value:

```text
expected value after the probe − value of keeping the incumbent
− probe acquisition cost
```

The earlier optimistic gate instead asked whether an upper bound on a rival's
absolute gain over the parent might exceed a lower bound on the lead. It bought
the probe in almost every shape/horizon and therefore did not estimate whether
the information itself was likely to change the deployment decision profitably.

## Frozen design — December 4, 2026

The local estimator was trained only on the prior focused frontier run's seven
distinct lengths: 2,887, 2,893, 2,897, 2,903, 2,909, 2,917 and 2,927. It
first averages seed-level post-probe incremental net value within each shape,
then predicts a new shape/horizon by averaging the three nearest distinct
calibration shapes (`k=3`). The policy buys a probe only when this predicted
net value is strictly positive. Neither seeds nor reuse horizons are treated
as additional independent training shapes.

The untouched test set contains 14 interleaved, previously unmeasured lengths
from 2,889 to 2,925, with five new seeds and seven reuse horizons. Before
collecting test probes, the run froze the nearest-neighbor predictions and
compared:

- **Incumbent only:** retain `(2, 32)`, no new probe.
- **Optimistic gate:** the earlier upper-bound purchase rule using its original
  calibration receipts.
- **Calibrated EV gate:** the frozen `k=3` local estimate above.

For counterfactual auditing, the experiment physically acquired a short probe
for every test shape/seed, but each policy is charged only when its frozen gate
would buy. Candidate choices from acquired probes were frozen before
independent full confirmations. The paired outcome charges the selected
candidate's confirmation cost relative to the lead and the probe fee. All arms
share those same measurements.

## Results

| Policy | Probes charged / 490 scenarios | Paying opportunities captured | False purchases | Missed paying opportunities | Mean incremental net |
|---|---:|---:|---:|---:|---:|
| Incumbent only | 0 | 0 / 75 | 0 | 75 | 0 ms |
| Optimistic gate | 420 | 70 / 75 | 345 | 5 | −7.35 ms |
| Calibrated EV gate | 65 | 40 / 75 | 25 | 35 | +11.40 ms |

The calibrated gate bought **85% fewer** probes than the optimistic gate and
had a paired shape-clustered advantage of **+18.75 ms per scenario** over it
(95% bootstrap interval **+1.81 to +29.64 ms**, resampling 14 shapes). Against
the no-probe incumbent, the calibrated gate's shape-clustered 95% interval was
**−1.16 to +29.89 ms**; the evidence is not yet conclusive that it improves
net value over doing nothing. Six of the 14 test shapes contained at least one
paying opportunity. One shape (2,913) had unusually high value; excluding it,
the calibrated gate's mean remained positive but fell to **+3.39 ms**.

The value estimate therefore improved on the deliberately optimistic gate in
this local transfer test, while trading recall for lower cost: it captured 40
of 75 paying shape/seed/horizon scenarios and missed 35. Scenario counts share
shape measurements and must not be interpreted as 490 independent trials.
This is evidence for a selective gate on one operator, GPU and narrow shape
neighborhood—not a production policy or generalization result.

The 420 acquired probe receipts and 3,360 full-confirmation samples all passed
exact output checks. The CUDA-focused suite passed 91 tests.

## Next falsification test

The next run should hold out an entire, nonadjacent size block rather than
interleave test sizes among calibration sizes. Freeze both the `k=3` estimator
and a support rule that abstains when calibration shapes are too distant.
Compare it against the same incumbent and optimistic baselines. The key
failure mode to test is whether the local value estimate merely recognizes
the narrow crossover neighborhood it was trained on. Do not tune `k`, the
support distance or the buy threshold on that holdout.

## Reproduction

```sh
python scripts/run_cuda_switch_value_gate.py \
  --output /path/to/fresh-dir \
  --legacy benchmark_results/cuda-veto-switch-row-max-20261204 \
  --calibration benchmark_results/cuda-switch-boundary-repeat-20261204
```

Artifacts: `benchmark_results/cuda-switch-value-gate-20261204`. The protocol,
frozen predictions, probe receipts, frozen decisions, confirmations and
per-scenario audit are stored separately.

Reproduce the shape-cluster bootstrap summary with:

```sh
python scripts/audit_cuda_switch_value_gate.py \
  benchmark_results/cuda-switch-value-gate-20261204/audit.json
```
