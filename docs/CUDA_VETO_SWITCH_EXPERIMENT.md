# Buying evidence to stop versus switch

The prior policy picks a candidate for full confirmation only when its
forecast net savings are positive. From that same decision, the experiment
separates two ways an observation can help:

- **Veto:** measure only the incumbent and prior candidate (two randomized
  pairs; four exact-checked samples). The observation can keep or cancel
  confirmation; it cannot change candidates.
- **Switch:** measure the incumbent and two candidates (two randomized
  triplets; six samples). The observation can change candidates; it cannot
  cancel confirmation. If neither candidate clears the updated purchase
  threshold, keep the prior decision.

Both probes reuse host wall timestamps to forecast fresh-workspace
confirmation costs. The veto gate compares the projected downside of
confirming with its fee forecast. Outside the calibration size range, it
takes no credit for a positive lower bound on gains. The switch gate
compares the runner-up's optimistic net with the leading candidate's
nonnegative forecast floor and subtracts the projected fee. These are
heuristics, not calibrated values of information. The split policy buys
whichever action has the highest strictly positive margin. Stop decisions
from the prior remain stops in all arms; the unconditional arms buy only
when the prior would confirm.

Protocol parameters precede calibration, probe choices precede acquisition,
and confirmation decisions precede all full-menu audits. The held audit
uses separate resident campaigns at the same target dimensions, charges
all purchased acquisition and confirmation wall time, and excludes startup
and historical calibration. Three schedules and five reuse horizons
share receipts within a shape; replay rows are not independent workloads.

## December 4, 2026 — RTX 5060 Ti

Two fresh runs on eight new transpose dimensions and two incumbents.
There are 240 replay rows per arm, 165 with a prior confirmation.

| Policy | Probe purchases per run | Net vs. prior, first / repeat | Prior confirmations stopped, first / repeat |
|---|---:|---:|---:|
| Prior | 0 | 0 / 0 ms | 0 / 0 |
| Selective veto | 102 | +32.88 / +29.17 ms | 37 / 32 |
| Selective switch | 60 | −24.48 / −24.16 ms | 0 / 0 |
| Split | 102 | +2.73 / −3.15 ms | 23 / 20 |
| Always veto | 165 | +24.83 / +21.34 ms | 38 / 32 |
| Always switch | 165 | −54.17 / −53.30 ms | 0 / 0 |

Selective veto reduced unprofitable confirmations from 34 / 33 to 2 / 2
and missed 5 / 1 profitable rows, versus none for prior. Selective switch
never changed candidates. The split policy spent 45 of its 102 purchases
on switching, and its primary contrast against prior did not replicate
in sign. These are point estimates for this workload and device, not a
general ranking of probe types. The probes have different sample counts
and action spaces by design; this compares their utility at their actual
costs, not the effect of measurement type at equal budgets.

The follow-up should validate the veto gate in another operator family
with both in-range and extrapolated shapes, and include a switch-positive
control before tuning a joint dispatcher. Otherwise the comparison tests
wasteful switching in menus where switching rarely helps.

Both runs passed exact output checks on 960 probe samples and 6,912
full-confirmation samples. The 91 CUDA-focused tests passed.

Run `python scripts/run_cuda_veto_switch.py --output <fresh-dir>`.
Artifacts: `benchmark_results/cuda-veto-switch-20261204` and
`benchmark_results/cuda-veto-switch-repeat-20261204`.
