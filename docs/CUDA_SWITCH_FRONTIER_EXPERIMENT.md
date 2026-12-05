# Row-max switch frontier: selection is not purchase value

## First-principles question

A useful probe must do two different things: identify a candidate that beats
the incumbent, and create enough incremental value to repay its measurement
cost. The previous row-max transfer run had only one positive control near a
shape where the candidate ranking changed. Before fitting a purchase model, this
experiment maps the candidate boundary with independent measurements.

The fixed comparison is the same on all shapes: parent `(1, 128)`, lead
`(2, 32)`, rival `(2, 128)`. A six-sample switch probe is acquired first;
choices for all reuse horizons are frozen from that receipt. Then the lead and
rival each receive independent 12-pair confirmations. We report incremental
net value relative to deploying the lead, charging both the confirmation
campaign for the selected candidate and the probe when used. Reuse horizons
share the same probe and confirmation receipts, so they are counterfactual
scenarios, not independent samples.

## Broad frontier run — December 4, 2026

Twelve unseen row lengths from 2,303 to 3,301, three seeds and seven reuse
horizons produced 252 shape/seed/horizon scenarios. The probe selected the lead
at every point. No candidate switch could repay the probe and confirmation
costs; average incremental value was **−60.49 ms**, equal to the average
acquisition fee. This result says nothing about the known positive control at
2,903, which was not included in this holdout.

The independent full measurements showed a sharp transition in per-kernel
candidate gains around that known point. At 2,879, lead/rival gains over the
parent were 3.624/2.748 μs; at 2,939 they were 7.980/0.013 μs. This made a
focused repeat around 2,903 the next discriminating experiment.

## Focused boundary repeat — December 4, 2026

Seven sizes (2,887, 2,893, 2,897, 2,903, 2,909, 2,917, 2,927) were measured
with five seeds. The 2,903 point is an anchor replay; the others are new sizes.
That gives 245 shape/seed/horizon scenarios, 210 probe samples and 1,680
confirmation samples.

| Size | Paying switch scenarios / 35 | Captured | Mean net value vs. lead |
|---:|---:|---:|---:|
| 2,887 | 0 | 0 | −103.04 ms |
| 2,893 | 0 | 0 | −88.42 ms |
| 2,897 | 9 | 9 | −24.68 ms |
| 2,903 | 9 | 9 | −28.86 ms |
| 2,909 | 11 | 11 | −5.34 ms |
| 2,917 | 0 | 0 | −74.60 ms |
| 2,927 | 0 | 0 | −80.04 ms |

Every detected paying opportunity occurred at reuse horizons of 256,000 or
more; most were at 512,000 and 1,024,000. The short probe selected the rival
on 25/35 scenarios at each of 2,897, 2,903 and 2,909, but many of those
switches at shorter reuse horizons did not repay the probe. Across all 245
scenarios, the incremental mean remained negative because most shape/horizon
combinations did not justify acquisition. This separates candidate selection
from purchase timing: a correct switch is not automatically an economically
good probe.

The crossover appears narrow in this sample and does not support a smooth
size-general rule. The 2,903 anchor and adjacent sizes were measured in the
same focused run, so these counts are exploratory, not an independent estimate
of future crossover probability. It would be invalid to use these results both
to define a size band and to claim that the band generalizes.

The next experiment should freeze a purchase policy from a separate calibration
partition, then test it on fresh sizes and seeds. Its policy must use an
estimate of *incremental* value of information—probability of a ranking change
times recoverable gain, minus acquisition cost—not the rival's optimistic
absolute gain over the parent. Compare it against no probe and the current
optimistic gate. Report net value, missed paying switches and false purchases
with uncertainty grouped by shape.

All output checks passed in both runs. The CUDA-focused test suite passed 91
tests.

Artifacts:

- `benchmark_results/cuda-switch-frontier-20261204`
- `benchmark_results/cuda-switch-boundary-repeat-20261204`

Run the broad frontier with:

```sh
python scripts/run_cuda_switch_frontier.py --output /path/to/fresh-dir
```

The same runner accepts explicit `--sizes` and `--seeds` for a prospectively
declared follow-up; never reuse an output directory.
