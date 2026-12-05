# CUDA second-probe feedback replay

This follows the [one-probe experiment](CUDA_PROBE_DEPLOY_EXPERIMENT.md):
does revealing one genuine measurement improve the next probe at the same
measurement budget?

## Protocol

Two workloads, two fixed first-probe states per workload, and four paired
replays per state. The transpose incumbent was upgraded from direct strided
write to the padded 16×16 tile. The elementwise incumbent was deliberately
off the known optimum (2 items/thread, 64 threads/block) to leave testable
headroom. In each state the remaining menu had at least one clear winner
and one clear loser against the incumbent at **both** independently
measured calibration dimensions. Calibration results were hidden from the
model and did not select or alter the predefined menus.

Both arms shared the first probe identity, parent, randomized menu labels,
and model seed. Each used one model call for its second probe and the same
logical two-probe budget. Only the feedback arm saw the first measurement,
including the comparison verdict and labeled latencies. The control saw
that the receipt was withheld. Neutral padding matched observed prompt
tokens exactly in all 16 paired replays (241–243 tokens per call,
64-token completion cap); padding controls length, not the possible effect
of filler tokens. Sixteen separate one-token calls were used for preflight.

The runner froze choices before measuring the selected second probes and
the holdout surfaces. A receipt for a candidate remeasured at the search
dimension was reused across arms and blocks. Both policies use the same
deployment rule: among probes with a paired lower speedup bound above
1.02× versus the parent at the search dimension, deploy the one with the
highest point estimate; if neither qualifies, retain the parent. The
primary endpoint is a paired lower speedup bound above 1.02× on **both**
holdouts versus the deployment after the shared first probe alone. An
invalid choice remains in the denominator and adds no second probe.

## Results — December 3, 2026

| Workload and first-probe result | Receipt visible | Receipt withheld |
|---|---:|---:|
| Elementwise, no clear win | 4/4 | 3/4 |
| Elementwise, clear win | 0/4 | 0/4 |
| Transpose, direct strided write loses | 4/4 | 3/4 |
| Transpose, unpadded tile loses | 2/4 | 2/4 |
| Total incremental wins | 10/16 | 8/16 |

The two arms differed in four choices. In two pairs only the feedback arm
won; in none did only the withheld arm win. Relative to the incumbent
rather than the first-probe deployment, second probes beat the parent
in 12/16 and 9/16, respectively. Neither arm produced a material
incremental deployment loss under the shared gate. All 240 holdout
executions passed exact output validation.

This is a small, directional result on four states, two kernels, one GPU
and one `qwen2.5-coder:7b` digest. The 16 pairs reuse hardware evidence; they
are not 16 independently measured workload states. Also, calibration
required headroom against the parent, not against the first-probe winner:
once the first elementwise probe cleared the gate, no sampled second choice
produced a material incremental gain. The next test should calibrate headroom
against the **first-only deployment** as well, add independently measured
states, and compare against a fixed probe heuristic at the same budget.

Runner: [`run_cuda_second_probe.py`](../scripts/run_cuda_second_probe.py).
The protocol, frozen model calls, timing pairs and scores are retained in
`benchmark_results/cuda-second-probe-20261203/`.

## Follow-up: stratifying by residual headroom

The [residual-headroom runner](../scripts/run_cuda_probe_headroom.py) fixes
four states before measuring. Each workload contributes one expected
headroom state and one expected exhausted state. The first-only deployment
must agree at the search dimension and at both independent calibration
dimensions. Headroom requires at least one remaining candidate whose paired
lower speedup bound exceeds 1.02× against the first-only deployment at both
calibration dimensions and which also clears the original parent. Exhausted
means every candidate has at least one calibration dimension at which its
upper bound against the first-only deployment is at most 1.02×. An
inconclusive or unexpected state aborts before model decisions; calibration
timings and strata are withheld from all selectors.

Within each state, six paired replays share the first probe, model seed,
candidate menu, and one additional probe allowance. A third arm selects the
first available entry from a fixed workload-specific ranking, informed by
earlier runs and frozen before new measurements. The heuristic gets the
same probe allowance but uses no model call and does not see the receipt.
Both model arms had exactly equal observed input-token counts within each
pair. The shared search-time promotion rule and the two-size held-out win
criterion are unchanged. Identical candidate measurements are reused.

| Calibrated state | Feedback | Receipt withheld | Fixed heuristic |
|---|---:|---:|---:|
| Elementwise, residual headroom | 6/6 | 5/6 | 6/6 |
| Transpose, residual headroom | 6/6 | 3/6 | 6/6 |
| Elementwise, exhausted | 0/6 | 0/6 | 0/6 |
| Transpose, exhausted | 0/6 | 0/6 | 0/6 |

All 240 holdout executions passed exact output validation. In the headroom
stratum, only the feedback arm won in four pairs, and only the withheld arm
won in none. Mean deployed speedup versus the first-only deployment was
1.194× with feedback, 1.130× without it, and 1.194× for the fixed heuristic
(arithmetic means of each replay's geometric mean across the two holdout
dimensions). No arm recorded a material incremental deployment loss.

Feedback helped over withholding on these states, but did not outperform the
fixed ranking. Moreover, both headroom states retained the original parent
after probe one; both exhausted states promoted probe one. This design does
not identify the effect of residual headroom separately from whether the
first probe was promoted. Nor does it show that a selector can recognize
exhaustion online or save a probe: every arm still chose a second candidate.
The next suite should cross first-probe promotion with residual headroom
and test a stop-or-probe policy on independent states where the fixed
ranking is not already at the ceiling. There are four hardware states here,
not 24 independent workload observations.

Artifacts: `benchmark_results/cuda-probe-headroom-20261203/` contains the
frozen protocol, calibration and holdout timings, model calls, and scores.

## Follow-up: stop or probe after a successful promotion

The [stop-or-probe runner](../scripts/run_cuda_stop_probe.py) fixes the
original parent to direct transpose and requires the first probe to clear
the 2% promotion gate at the search size and both independent calibration
sizes. Three first probes passed: unpadded 32×32 (2.29× search speedup
over the original parent), padded 16×16 (4.01×), and padded 32×32 (4.79×).
The first two independently calibrated as having headroom relative to the
new incumbent; the third calibrated as exhausted within this menu.

Each state was replayed eight times. Both model arms knew which first
probe was already deployed; only one saw its measured latencies. Each
could explicitly stop or spend one additional measurement on a menu
candidate. The fixed ranking from the prior experiment always probes;
the always-stop control never probes. Paired model inputs had identical
observed token counts. A win requires clearing the search gate against the
promoted incumbent, then clearing the same 2% paired lower-bound criterion
at both holdout sizes. The evaluator measured every possible second probe
after freezing decisions to audit missed opportunities; these off-policy
measurements are not charged as policy probes.

| Policy | Incremental wins, headroom (16) | Second probes, exhausted (8) | Wins missed by stopping (headroom) |
|---|---:|---:|---:|
| Receipt visible | 11 | 8 | 0 |
| Receipt withheld | 10 | 8 | 0 |
| Fixed probe ranking | 16 | 8 | 0 |
| Always stop | 0 | 0 | 16 |

Neither model arm returned STOP in any of its 24 replays. Neither found a
win in the exhausted state. The visible arm's sole extra paired win
occurred in the padded-16×16 state, where the remaining menu contained one
winner and one loser. This shows that further improvement is measurable
after successful promotion, but does not demonstrate reliable stopping,
an advantage over the fixed ranking, or a general feedback effect. The
fixed ranking reached the win ceiling in both headroom states, and the
24 pairs are replays of just three states of one workload, one model,
and one GPU.

All 96 holdout executions passed exact output validation. Artifacts:
`benchmark_results/cuda-stop-probe-20261203/`. A useful next control is an
explicit probe-cost policy with a frozen stop/probe threshold and
evaluation on new states whose best next move does not follow a single
workload-specific ranking.

## Follow-up: explicit cost and economic payback

The [cost replay](../scripts/run_cuda_probe_cost.py) predeclared four states
across the elementwise and transpose workloads. All first probes had to
clear the 2% promotion gate at search and both calibration sizes. A second
probe costs 0.20 units, where one unit is the incumbent's total projected
latency over a fixed usage horizon. This is an experimental price, not
measured benchmark wall time. Promotion still uses the 2% technical gate;
economic payback requires a technical win and a lower confidence bound on
latency savings above 20% at both holdouts (equivalent to a speedup above
1.25×). Net utility uses the worse of the two held-out point savings after
search-time promotion, minus cost if a probe was taken.

All four states passed their frozen calibration. In the elementwise
ranking-miss state the fixed choice saved 9.0% and the alternative 45.2%;
both cleared the technical gate. In the padded-16×16 transpose state the
better second candidate saved 15.5%: a technical win but not a payback.
Figures here are the smaller point saving across the two holdouts.

Each state was replayed six times with one call per model arm. Both arms
received the same first measurements and objectives; one also received
the numerical price. Every pair had exactly matched input-token counts.
An unused probe costs zero; evaluator-only counterfactual runs are not
charged to the policies.

| Policy | Probes (of 24) | Stops without missing payback | Paybacks missed by stopping | Profitable probes | Mean net utility |
|---|---:|---:|---:|---:|---:|
| Price disclosed | 18 | 3 | 3 | 7 | +1.09% |
| Price withheld | 17 | 1 | 6 | 5 | −2.48% |
| Fixed ranking | 24 | 0 | 0 | 6 | −0.95% |
| Always stop | 0 | 12 | 12 | 0 | 0.00% |

The disclosed-price policy did not reduce total probe count relative to
withholding the price. Its stops aligned better with opportunity, and its
probe choices more often paid back. It still probed all six times in the
transpose state with a technical but unprofitable improvement. Its slight
aggregate advantage is descriptive: there were only four hardware states,
one price, and one model/GPU. The utility excludes model inference,
deployment, and real benchmark wall-clock costs; this is not an operational
cost estimate.

All 192 holdout executions passed exact output checks. The run is archived
at `benchmark_results/cuda-probe-cost-20261203/`. A next experiment can vary
the disclosed price or reuse horizon on the same states to test whether
decisions move with the break-even threshold, then validate against
measured benchmark and inference costs.

## Follow-up: price sensitivity and measured break-even (December 4, 2026)

The [price-sweep runner](../scripts/run_cuda_probe_price_sweep.py) held the
four states, first receipts, and candidate menus fixed. Within each replay
it randomized the order of three disclosed prices (5%, 20%, and 60% of
incumbent lifetime latency), sharing the seed and menu labels. All 24
triplets had exactly matched input token counts; every one of the 72
decisions was valid. The prices are experimental treatments; the timed
operational cost calculation is separate.

| Disclosed price | Probes | Recovered cost | Stops without missing payback | Mean net utility |
|---|---:|---:|---:|---:|
| 5% | 22/24 | 13/24 | 0/24 | +13.12% |
| 20% | 21/24 | 7/24 | 0/24 | −1.65% |
| 60% | 22/24 | 0/24 | 2/24 | −37.29% |

Three triplets stopped at a lower price but probed at an adjacent higher
price. At 60% the measured menus contained no candidate able to recover
the disclosed cost, yet the model still probed 22 times. The sweep shows
no useful aggregate decrease in probing on these states, not that models
in general are insensitive to cost.

After freezing decisions, the runner measured eight dedicated probe
campaigns; each included 12 randomized pairs of incumbent and challenger
processes, startup and exact output checks. Campaigns took 2.98–3.07 s;
median decision call time was 0.213–0.214 s across prices. Under serial,
non-overlapping execution, amortizing the measured benchmark cost over
conservative per-invocation CUDA kernel savings took roughly 0.33–2.29
million invocations across verified candidates. For model-selected
verified candidates, charging the corresponding decision call as well
gave 0.36–2.46 million. These are estimates for this harness, not service
latency or monetary costs; in-process measurement, background overlap and
real traffic horizons may change them. The 192 holdout executions were
fresh repetitions at evaluator-only dimensions used in the prior run,
not a new size-generalization test.

The next operational comparison should measure a persistent-process
benchmark and put the break-even decision in a deterministic gate: allow
the model to propose a candidate or estimate its potential, but compare
the projected reuse horizon with the measured cost in code.

Artifacts: `benchmark_results/cuda-probe-price-sweep-20261204/`.
