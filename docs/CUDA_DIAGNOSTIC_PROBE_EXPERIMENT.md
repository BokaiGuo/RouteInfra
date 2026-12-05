# Can targeted probes repay their acquisition cost?

The relevant uncertainty is the one that can change which full confirmation
to buy. A short measurement of the leading kernel cannot observe an
alternative kernel, and a kernel timer does not measure the complete wall
cost of verification. The experiment isolates the information used for
each decision under a shared cap of six checked CUDA samples.

- **Fixed gain:** three randomized incumbent/nominee pairs; update only the
  nominee's kernel savings.
- **Fixed ranking:** two randomized incumbent/nominee/runner-up triplets;
  update both savings estimates and allow a different candidate.
- **Fixed cost:** the same physical receipt as fixed gain; ignore the
  kernel timings and use campaign wall time multiplied by the historical
  full-to-short factor to forecast confirmation cost.
- **Targeted:** choose one of the three using the largest optimistic
  correction to the old decision. The selective variant additionally
  requires that optimistic correction to exceed estimated acquisition cost.
- **Prior:** make the purchase decision from calibration without acquisition.

The runner loads only calibration from the preceding row-reduction
experiment, checking the GPU and binary fingerprint. Six new target sizes
are crossed with five reuse horizons and three paired acquisition schedules.
The method choices are frozen before acquisition; the confirmation decisions
are frozen before the full-menu audit. Acquisition uses target minus two.
All purchased acquisition and confirmation wall time is charged, including
rejected confirmations. Worker startup and historical calibration are excluded.
The cap matches sample count, not statistical precision or exact wall time.
Replay rows share short receipts and held confirmations across horizons.

## December 4, 2026 results

Two runs on the RTX 5060 Ti with the same frozen protocol and fresh physical
acquisitions and held timing. Each run has 90 replay rows per arm.

| Policy | Mean net per decision, first / repeat | Missed profitable rows, both runs |
|---|---:|---:|
| Prior | +20.25 / +20.11 ms | 12/60 |
| Fixed gain | +12.21 / +11.75 ms | 9/60 |
| Fixed ranking | +14.14 / +13.99 ms | 6/60 |
| Fixed cost | +7.65 / +7.35 ms | 12/60 |
| Targeted | +10.85 / +10.68 ms | 6/60 |
| Targeted, selective | +17.78 / +17.64 ms | 9/60 |

The preregistered code-level contrast, targeted minus fixed gain, was
−1.36 / −1.07 ms per replay row. On the 33 rows routed to ranking the
contrast was +5.16 / +5.71 ms; on the 27 rows routed to cost it was
−10.86 / −10.54 ms. These are conditional comparisons to fixed gain, not
evidence that all cost probes are inherently bad. Notably, the current cost
probe measures a short campaign and extrapolates the full wall using a
historical ratio; it does not directly measure the cost component in doubt.

At size 2161 with 80k reuse, the ranking probe selected the 128-thread
alternative while fixed gain stopped, in all three paired schedules in the
first run. Those schedules share one held comparison. That genuine
decision difference was too infrequent to pay for blanket measurement.
The selective policy bought 18 probes per 90 replay rows, but none of them
were ranking probes and its higher acquisition spend was not earned back.

Next, separate uncertainty **a probe can resolve** from uncertainty that
merely appears large in prior receipts. In particular, validate a
setup-versus-marginal-time cost estimator on independent sizes before using
its output to route; compare it to a selective top-two measurement with
frozen triggers and the prior-only control. These runs do not test an LLM
or establish generalization across operators or devices.

432 acquisition and 864 held samples passed exact output checks across
both runs; 74 CUDA-focused tests passed. Run
`python scripts/run_cuda_diagnostic_probe.py --output <fresh-dir>`.
The frozen plans, acquisitions and audit are in
`benchmark_results/cuda-diagnostic-probe-20261204` and
`benchmark_results/cuda-diagnostic-probe-repeat-20261204`.
