# Receipt-first probe dispatch

Can prior receipts save model calls without giving up profitable probes?
This replay separates two reasons to skip a call: the visible menu cannot
repay a probe, or a measured candidate already clears the payback threshold.

## Protocol

- Reuse the resident transpose binary, two incumbents, three candidates per
  incumbent, and 12 randomized correctness-checked pairs per campaign.
- Import only calibration receipts matching the binary, source and GPU
  context; remeasure remaining comparisons at dimensions 1013 and 1429.
  Prior holdout records are not loaded. Freeze all policy actions before
  collecting the six model replies. Then audit at new dimensions 1171 and
  1601. The reuse horizons are 10k, 100k and 1M.
- Compare always calling the model, stopping before calling only when every
  candidate is ruled out, and receipt-first (same stop rule, plus probe the
  best conservative forecast without a call when one is qualified). All
  calling arms share one reply per incumbent/seed and the same post-call
  rejection rule. The limit is one candidate probe per replay.
- Test complete receipts, removal of the padded-32 receipt, and no receipts.
  Missing evidence does not rule out a candidate. The stop rule uses the
  favorable endpoint of calibration forecasts and the direct-probe rule
  uses the conservative endpoint. These endpoints are heuristic plug-in
  estimates, not calibrated prediction intervals for held shapes.
- Charge measured call wall time and steady-state probe wall time. Do not
  charge for assembling the historical receipt cache or cold worker start.
  The oracle chooses the best of the finite menu or no probe on each held
  size and charges the probe even if the candidate fails technical promotion.
  Positive net is a held point estimate, not a significance test.

## December 4, 2026

RTX 5060 Ti, local Qwen2.5-Coder 7B. All six real calls chose the direct
kernel, which was unprofitable on both incumbents. The physical holdout
audit executed 288 exact-output-checked samples.

| Visible receipts | Policy | Call slots used (of 18) | Profitable held opportunities missed (of 8 per seed) |
|---|---|---:|---:|
| Complete | Always call | 18 | 8 |
| Complete | Stop only | 15 | 8 |
| Complete | Receipt-first | 6 | 2 |
| Hide padded-32 | Receipt-first | 12 | 4 |
| None | Receipt-first | 18 | 8 |

Call slots are incumbent × horizon × seed, not physical calls. Opportunity
counts are incumbent × horizon × held size at each seed; all three seeds
yielded the same counts. Horizons, seeds and receipt masks reuse the same
measurements. In the complete-cache replay, 3 avoided call slots came from
early stopping and 9 from routing directly to a receipt-backed candidate.

The two remaining misses are both the padded-16 incumbent at 100k reuse.
The calibration range straddled payback, so the gate deferred to the model.
The model proposed the direct kernel; the post-call filter rejected it.
The held menu's best probe would have netted +0.060 s and +0.121 s.
There were no profitable model selections to lose by bypassing the model in
this run. This tests reuse of measured knowledge, not LLM search or safety
of pruning under performance drift.

The next comparison should target this ambiguous band: use fresh cost-matched
states to compare calling the model against a cheap repeat measurement or
blind short probe, and include states where each option can win.

Run `python scripts/run_cuda_precall_screen.py --output <new-dir>`. The
original run is in `benchmark_results/cuda-precall-screen-20261204` with
the compatibility decisions, frozen plans, replies and held audit.
