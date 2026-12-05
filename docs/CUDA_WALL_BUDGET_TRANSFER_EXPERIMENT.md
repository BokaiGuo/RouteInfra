# Reuse-gated exploration under a common wall-time budget

## Frozen protocol

The previous row-max trial matched probe counts but not wall time. This run
transfers the policy structure, not row-max measurements, to CUDA transpose
on the same RTX 5060 Ti. It compares a deployed padded 16×16 tile with a
padded 32×32 challenger. Eight calibration sizes and 19 disjoint test sizes
were frozen before collection; three timing seeds repeat the test queue.

All exploration arms have a nominal 0.6 s resident wall budget per queue
and reuse horizon. The three gated arms share a pre-probe rule: expected
reuses times the local predicted saving must exceed the sum of the two
stage reservations. From the two closest calibration shapes, take median
full-pair savings and reserve 1.25× the maximum observed wall time for each
stage. This is a heuristic, not a guaranteed cost bound.

The arms differ only in ordering: ascending shape, cheapest predicted
measurement first, or predicted net divided by reserved cost. A receipt-ranked
ablation removes the pre-probe rule; abstention spends nothing. Confirm only
after the two-pair short test and another budget check; accept a switch only
after 12-pair confirmation. A separate 12-pair campaign scores accepted
switches. Charge observed wall time for every pursued stage, including failed
ones. This is a replay of common GPU receipts with reservation and actual
debit, not a hard runtime deadline. All queues stayed within budget in this
run. Calibration, worker startup, and audit-only timing are not charged.

## Results

At the frozen primary horizon of 64,000 reuses, all gated arms bought zero
probes. The no-gate ablation bought 27 short probes, made no switches, and
netted −7.18 ms/scenario. The gate saved that expense but rejected three
paying point estimates, all timing repeats of size 593. At 8,000 reuses
the same saving in probe cost came without any measured paying opportunity.
The primary horizon did not distinguish ranking policies.

The prespecified 512,000-reuse secondary horizon produced different choices:

| Policy | Short / confirm / switch | Mean charged per queue | Mean net / 57 scenarios |
|---|---:|---:|---:|
| Abstain | 0 / 0 / 0 | 0.000 s | 0.00 ms |
| Fixed order | 21 / 18 / 18 | 0.415 s | +130.30 ms |
| Cheapest first | 21 / 18 / 18 | 0.415 s | +130.30 ms |
| Receipt rank | 18 / 15 / 15 | 0.545 s | +191.37 ms |

The receipt arm earned 67.93 ms/scenario more gross savings than cheapest
first and spent 6.86 ms/scenario more, for a +61.07 ms net point estimate.
It did not win because its selected measurements were cheaper. It did spend
more of the common budget, so this does not isolate a ranking effect at
exactly matched realized cost. Fixed and cheapest happened to coincide on
this grid. The receipt gate and its ablation made the same purchases at
512k. Budget reservations blocked 18 of the 39 paying scenarios for receipt
rank, versus 15 for cheapest first, illustrating that maximizing the count
of captured opportunities is not the same as maximizing their net value.
No accepted switch failed to pay back in the independent point estimates.

All 672 calibration, 1,596 decision-stage, and 1,368 held-out CUDA timing
samples passed exact output checks. Timing seeds and reuse horizons are
not independent workloads. The result is one operator transfer on one GPU
with fresh operator-specific calibration, not evidence of zero-shot
transfer or LLM learning.

The next test should calibrate cost and reuse-eligibility on disjoint data
so the primary regime has both admitted and rejected paying states. Use
multiple independent workload queues and a net-value versus charged-cost
curve; compare rankings at common realized-cost checkpoints rather than
at one nominal cap.

## Reproduction

```sh
python scripts/run_cuda_wall_budget_transfer.py --output /path/to/fresh-dir
python scripts/plot_cuda_wall_budget_transfer.py /path/to/fresh-dir
```

Archive: `benchmark_results/cuda-wall-budget-transfer-20261204`. It contains
the frozen split and plans, costs and decisions, independent holdout samples,
per-scenario audit, and PNG/PDF figures for net value and wall charges.
