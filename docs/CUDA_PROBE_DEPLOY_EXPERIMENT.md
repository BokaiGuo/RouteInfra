# CUDA one-probe search and deployment replay

This experiment separates two decisions from the
[feedback-presentation replay](CUDA_FEEDBACK_PRESENTATION_EXPERIMENT.md):
which candidate deserves one measurement, and whether that measurement
justifies replacing the incumbent.

## Protocol

[`run_cuda_probe_deploy.py`](../scripts/run_cuda_probe_deploy.py) reuses the
archived elementwise CUDA runner and builds a separate
[transpose workload](../examples/performance_evolution/transpose_probe.cu).
Workloads, parents, candidate menus, sizes, and success thresholds were
written to the protocol before calibration. Calibration acted as a gate;
the runner did not reselect cells based on these measurements.

| Cell | Parent | Calibration sizes | Single search size | Hidden evaluation sizes |
|---|---|---|---|---|
| Elementwise | 1 item/thread, 128 threads/block | 812441, 1193407 | 999827 | 943877, 1411951 |
| Square transpose | Direct strided write | 989, 1453 | 1249 | 1109, 1571 |

The high-headroom gate requires one candidate's paired bootstrap lower
speedup bound to exceed 1.05× over the parent at both calibration sizes.
For aggregate low headroom, every candidate must have at least one size
whose corresponding upper bound is at most 1.05×. Calibration results and
hidden sizes are kept out of the model prompts.

Each cell has six blocks on one RTX 5060 Ti. In each block, the LLM
(`qwen2.5-coder:7b`), a uniform random baseline, and a fixed workload-specific
heuristic pick one non-parent candidate. The heuristic picks 1 item/thread
and 256 threads/block for elementwise; it picks a padded 32×32 tile for
transpose. Each logical probe receives one parent/candidate receipt from
12 paired search-size measurements; a repeated candidate reuses its
receipt, so these are not independent hardware repetitions across blocks.
All three selectors have the same physical measurement allowance per
decision, not the same inference cost.

Deployment replays two policies against every selected probe: a deterministic
gate and a model given the same receipt, **including the gate verdict**.
The deterministic policy promotes if the lower bootstrap bound exceeds
1.02× at the search size. An always-retain control deploys the parent without
a probe. A validated win requires the lower bound to exceed 1.02× at **both**
hidden sizes. The trial-level denominator includes invalid proposals and
deploy decisions. The model decision is only a replay, not actual promotion
of a live service.

## Results — December 3, 2026

Both calibration gates passed. The closest elementwise challenger in the
calibration produced point speedups of 1.001× and 0.995×. The strongest
transpose challenger measured 4.52× and 5.03× against direct transpose.

| Cell | Probe selector | Validated held-out wins | Best held-out mapping picked | Mean two-size speedup |
|---|---|---:|---:|---:|
| Elementwise | LLM / random / heuristic (each) | 0/6 | — | — |
| Transpose | LLM | 6/6 | 2/6 | 4.03× |
| Transpose | Random | 6/6 | 0/6 | 3.23× |
| Transpose | Fixed heuristic | 6/6 | 6/6 | 4.83× |

Mean speedup is the arithmetic mean across blocks of the geometric mean
over the two hidden sizes. The transpose table reports choices under
one-probe deployment; both policies accepted the same probes. In
elementwise both policies kept the parent in all 18 arm decisions. They
promoted all 18 in transpose and had no held-out deployment losses. This
agreement is not evidence that the model independently made a better
deployment decision: it saw the deterministic verdict.

All 384 holdout executions passed exact output comparison. Compute
Sanitizer memcheck found zero errors for each of the four transpose mappings
at size 1109, outside the timed campaign. Artifacts, including the protocol,
calibration, frozen decisions, exact prompts, 10 unique search receipts,
held-out measurements and results, are in
`benchmark_results/cuda-probe-deploy-20261203/`.

## Interpretation and decision

The positive control verifies that this search/deployment split can expose
and retain substantial speedups. It does not show feedback-driven discovery:
all three transpose probes beat the deliberately weak parent, and the
strong fixed heuristic beat the LLM on probe quality. The random arm's
0/6 best picks is a realized draw, not the probability of choosing the best
mapping. No pooled treatment significance or cross-device claim is
warranted from two workloads, one device, and one model.

Keep promotion deterministic by default. To evaluate the LLM as a probe
selector, build the next suite around a credible incumbent and calibrated
menus with winners **and** losers; include same-rung comparisons against
the best available fixed heuristic. Report both threshold wins and distance
to the best gated deployment. To attribute gains to feedback, randomize
access to a prior measurement before a subsequent probe selection, with
identical probe budgets, rather than crediting this one-shot proposal for
reading the receipt afterward.

The [second-probe replay](CUDA_SECOND_PROBE_EXPERIMENT.md) implements this
paired feedback contrast on independently calibrated menus.
