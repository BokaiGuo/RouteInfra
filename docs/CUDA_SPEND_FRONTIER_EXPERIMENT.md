# CUDA discovery: net benefit at common actual-debit limits

The preceding [transfer run](CUDA_WALL_BUDGET_TRANSFER_EXPERIMENT.md) held the
nominal cap constant but not expenditure. This run asks whether receipt ranking
earns its benefit earlier, after charging the actual wall time of each stage.

## Frozen protocol

- 32 previously unused square transpose sizes in eight disjoint four-size
  queues; three measurement seeds per queue. Same RTX 5060 Ti, archived
  binary (hash checked), padded 16×16 incumbent and padded 32×32 challenger.
- Choose the smallest horizon nearest half admission among mixed horizons,
  using leave-one-size-out forecasts and only calibration states with reserves
  up to 800 ms. At the resulting 160,000 reuses, two of four cap-feasible
  calibration sizes passed. The horizon, queues, checks and per-size forecasts
  were serialized before measuring any evaluation size.
- Replay receipt rank, ascending size, and lowest reserve first under the same
  reuse gate. Also replay no-gate receipt rank and full abstention. No arm
  sees unpurchased measurements. Decisions are frozen before a separate
  12-pair deployment timing campaign.
- Each checkpoint scores the chronological prefix of completed short and full
  stages below that actual-debit limit. It charges failed stages, gives no
  switching credit until confirmation completes, and does not skip a pending
  stage to count later work. These are snapshots of the same 800 ms traces,
  not re-optimizations at each cap. Ties and unused budget are retained; no
  interpolation or promise of equal actual debits. Process startup, offline
  calibration and evaluation-only campaigns are outside the marginal cost.

## Findings

| Common debit limit | Receipt: actual spend / net | Fixed: actual spend / net | Receipt minus fixed net |
| ---: | ---: | ---: | ---: |
| 100 ms | 28.16 / −28.16 | 65.53 / +41.05 | −69.20 |
| 200 ms | 152.78 / +172.03 | 127.44 / +104.53 | +67.50 |
| 300 ms | 222.62 / +285.93 | 216.71 / +266.73 | +19.20 |
| **400 ms (primary)** | **259.70 / +353.62** | **253.83 / +342.50** | **+11.13** |
| 500–800 ms | 261.67 / +356.99 | 261.67 / +356.99 | 0.00 |

All figures are mean ms per queue, rounded independently. Lowest-reserve-first
and ascending size produced identical checkpoint scores here. The 400 ms
difference (descriptive paired queue bootstrap 95% interval [0.00, 33.38] ms)
comes from one of 24 queue–seed replays, with more spend on that replay. At
100 ms the receipt-ranked policy paid for some short tests but recorded no
confirmed switches; its median first-switch debit was 159.33 ms versus
90.25 ms for fixed order. At the final cap the three gated arms converge.
Removing the reuse gate yielded +363.64 ms net on 273.45 ms spent, versus
+356.99 ms on 261.67 ms with the gate; this exploratory comparison is not
evidence for strict superiority of either gate. The gated receipt arm
rejected 42 of 96 states before measurement and made 47 switches.

Interpretation: ranking changed when the same eventual benefit became
available; predicted final net per reserve did not reliably put cheap
confirmed gains first. There was no consistent advantage at common limits and
no evidence of an advantage at exactly equal actual spend. This is a paired
replay on a single kernel family and GPU, not five independent online runs or
an LLM feedback experiment.

A discriminating follow-up would reserve a new workload family and compare a
ranking based on predicted time to a first successful confirmation against
the existing rank and a frozen fixed policy. Predeclare a tight primary cap,
account for the probability that a short test earns no confirmation, and
report first profitable-switch debit as a separate outcome.

## Reproduction

Run from the repository root, with the prior transfer artifacts and matching
GPU available:

```bash
python scripts/run_cuda_spend_frontier.py --output benchmark_results/cuda-spend-frontier-rerun
python scripts/plot_cuda_spend_frontier.py benchmark_results/cuda-spend-frontier-rerun
pytest -q tests/test_cuda_*.py
```

The dated run is in `benchmark_results/cuda-spend-frontier-20261204`:
protocol, frozen forecasts and traces, raw receipts, independent holdout,
checkpoint audit, summary and two figures. All 4,992 per-configuration GPU
timings passed exact output checks (2,688 probe/confirmation and 2,304
holdout). All 108 CUDA unit tests passed.
