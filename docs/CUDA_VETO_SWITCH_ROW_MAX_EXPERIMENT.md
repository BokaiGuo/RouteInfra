# Row-max transfer: a switch can be correct and still not worth buying

## Question and protocol

The transpose experiment never changed candidates. That result cannot
distinguish a probe unable to recognize a better candidate from a workload
in which the two candidates rarely trade places. This follow-up keeps the
same policies and fee accounting, moves to row-wise maximum on an RTX 5060 Ti,
and measures two separate cohorts:

- **Transfer:** calibrate on four row lengths, then evaluate eight new lengths
  on both sides of the calibration boundaries. Each length has seven reuse
  horizons (8,000 to 1,024,000) and three acquisition/confirmation schedules,
  for 168 replay rows per arm. The main contrast is split vs. prior.
- **Functional controls:** use two historically selected lengths (2,111
  positive, 1,267 negative), with a fixed prior configuration `(2, 32)`
  and rival `(2, 128)`. These are freshly measured but excluded from transfer
  averages. In the always-switch arm, count a paying opportunity when full
  confirmation gives the rival positive net savings and an advantage over the
  lead greater than the switch probe fee. Count capture only when the policy
  selects the rival. This tests whether the update can use a purchased probe,
  not whether the acquisition gate correctly decides to buy one.

The runner writes protocol parameters before calibration, freezes purchase
plans before short probes, and freezes selection before independent full-menu
confirmation. Scores charge resident probe wall time and the selected
configuration's confirmation wall time. Historical calibration, process startup
and other offline audit work are excluded. Horizons share measurements within
a shape and schedule; 168 replays are not 168 independent workloads. The repeat
reruns the same design and schedules with fresh timings on the same GPU.

## Results — December 4, 2026

| Policy | Probe purchases per run | Net vs. prior, first / repeat (ms per replay) | Candidate switches per run |
|---|---:|---:|---:|
| Prior | 0 | 0 / 0 | 0 |
| Selective veto | 90 | −10.28 / −10.28 | 0 |
| Selective switch | 144 | −10.72 / −10.00 | 15 |
| Split | 144 | −9.53 / −8.82 | 15 |
| Always veto | 144 | −13.00 / −13.02 | 0 |
| Always switch | 144 | −10.72 / −10.00 | 15 |

The veto canceled all nine unprofitable confirmations without missing a
profitable opportunity in either run. Only one of its 90 purchases beat the
prior after fees in the first run, and none did in the repeat. The switch gate
bought on every eligible row, like always-switch. All 15 candidate changes
in each run came from one length (2,903); eight and nine purchases,
respectively, beat the prior after fees. The split policy bought 15 veto
probes and 129 switch probes in each run.

The positive control made 15 switches in each run, capturing 12/12 and 14/14
paying opportunities. The negative control had no paying opportunities and
made no switches. Thus the probe can select the better candidate, but an
optimistic bound on its possible upside did not make the acquisition gate
selective on this transfer set. The results do not establish a universal
probe policy or measure any incremental benefit of LLM feedback.

Next, estimate the frequency and magnitude of *paying* switches on separate
calibration shapes, with multiple crossover regions and non-crossover controls.
Freeze a purchase rule based on expected incremental net value, then compare
it against this optimistic gate and prior-only on unseen shapes. Report both
net value and paying switches missed, grouping uncertainty by shape rather than
counting reuse horizons as independent observations.

Across both runs, 600 probe samples and 4,320 confirmation samples passed
exact output checks. The CUDA-focused suite passed 91 tests.

```sh
python scripts/run_cuda_veto_switch.py --workload row_max --output /path/to/fresh-dir
```

Artifacts: `benchmark_results/cuda-veto-switch-row-max-20261204` and
`benchmark_results/cuda-veto-switch-row-max-repeat-20261204`, including protocol,
calibration, acquisitions, frozen decisions, confirmation and per-row audit.
