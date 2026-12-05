# Buying information near the CUDA probe payback boundary

An information source is worth buying only if it changes the subsequent
confirmation decision enough to earn back its own cost. Catching more
profitable confirmations is therefore not the same as earning more net time.

## Protocol

- Use the two transpose incumbents, same resident CUDA binary and measured
  historical receipts from the pre-call screen. Test four new target sizes
  (1199, 1647, 1213, 1661), each at three predeclared reuse horizons.
- **Prior only:** use the nearest receipt, a point savings estimate, the
  existing 1.02× technical gate on the prior's ratio lower bound, and a
  confirmation-cost estimate scaled by the square of the size ratio.
- **Ask model:** give the exact same numerical receipt cards and costs to
  the local model and ask it to buy one full confirmation or stop.
- **Short probe:** nominate the candidate with the best projected net from
  those cards, measure it on target size minus two with three randomized
  pairs, and update the savings estimate. Apply the same technical threshold
  and unchanged follow-up cost forecast. The three-pair interval is a
  decision heuristic, not a calibrated coverage claim.
- Both acquisition arms have a common 0.50 s result-acceptance cutoff.
  Late/invalid results revert to prior-only, but measured time is still
  charged. This is not a hard cancellation deadline or equal realized spend.
  Warm-up, worker startup, and old receipt collection are excluded.
- Freeze decisions before measuring all menu candidates with 12 paired
  samples on each untouched target size. Charge full confirmation to any
  arm that buys it, even if it fails promotion. The finite-menu oracle
  chooses after seeing these measurements and pays full confirmation, but
  does not pay an acquisition fee. Report both missed opportunities and
  net time after all charged costs.

## December 4, 2026

RTX 5060 Ti, local Qwen2.5-Coder 7B, 12 paired decision cells. There were
eight profitable full-confirmation opportunities by held point estimates.
All 72 acquisition samples and 288 confirmation audit samples passed
exact output checks. The three horizons share each target's confirmation
measurements; the 12 cells are not independent workloads.

| Arm | Median acquisition | Confirmations bought | Missed opportunities | Mean net per cell |
|---|---:|---:|---:|---:|
| Prior only | 0 ms | 7 | 1/8 | +98 ms |
| Ask model | 347 ms | 0 | 8/8 | −373 ms |
| Short probe | 41 ms | 8 | 0/8 | +60 ms |

No acquisition exceeded the cutoff. All 12 model replies were valid
stops; this establishes behavior under this prompt, not why the model
stopped. The short probe did not discover a different candidate:
its nominee was always padded 32×32. It changed one purchase decision,
at size 1213 and 80,000 reuse. The held confirmation was worth 39.0 ms
after its own cost; acquiring the short receipt took 27.9 ms, leaving
11.1 ms net for this cell. Paying for short probes on the other 11 cells
made the blanket short-probe policy worse than reusing old receipts.

The next experiment should predeclare a short-probe trigger based on
confirmation-cost uncertainty and the distance to the payback threshold,
then test on fresh candidates and workloads. It needs both ranking changes
and cases where validating a borderline candidate can avoid a loss. Compare
the trigger against both existing deterministic policies, and use a separate
fixed arithmetic read-back control before interpreting model decisions.

Reproduce with `python scripts/run_cuda_boundary_information.py --output <new-dir>`.
The original run is in `benchmark_results/cuda-boundary-information-20261204`;
`frozen_decisions.json` has the receipt cards, replies and acquisition data,
and `audit.json` contains the held counterfactuals and charged net time.
