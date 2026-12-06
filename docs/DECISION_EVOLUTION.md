# Decision evolution: feedback vs. prior vs. cost

The serving research target is selection of experiments under uncertainty, not online
LLM control. Kernel evolution remains a separate research loop and shares the
principle of independent, fail-closed confirmation.

## Reproduction and evidence levels

`routeinfra.research.decision_evolution` implements a common offline policy interface,
with `sense`, `reason`, `act`, `hold`, and `stop`; a bounded finite-horizon belief
planner; a complete counterfactual action matrix; and a three-arm replay.
NoProbe does not measure. Blind pays for and experiences the probe but receives
no result. Informed receives the result. Report Informed − Blind, Blind − NoProbe,
and Informed − NoProbe separately. Blind − NoProbe is not pure observer effect if the
action changes. Before causal interpretation, balance physical replay order, verify
state restoration, and compare probe costs and no-change repeats.

The workflow scorer rewards completion and charges elapsed time, deadline misses,
failures, off-path GPU seconds and external tokens. Elapsed time already includes
on-path delays. Wall-clock budget accounting is based on adapter-reported costs;
the adapter is responsible for deadlines and for enforcing resource/correctness
gates. Regret uses the best measured action in the frozen menu, not an extrapolated
oracle. Normalized decision efficiency is undefined when measured headroom over
hold is negligible.

This command re-scores the archived physical SGLang crossover measurements; it
does not rerun an engine or convert the data into a live causal comparison:

```bash
python -m scripts.audit_sglang_decision_utility \
  benchmark_results/sglang-stage2-cross-cal-v1/cells.json \
  --deadline-ms 1000 --weights 10 1 3 5 1 0
```

The unit is an archived crossover cell, not a per-workflow P99. The protocol used
steady replay, not a measured pool cutover. The supplied weights demonstrate the
scorer; do not optimize weights or thresholds on the report's test set.

Local check on 2026-12-06: 12 complete crossover cohorts (36 uninstrumented
cells) re-scored. Retrospective point-estimate winners were 9 KV, 2 schedule
and 1 hold. These counts do not supersede the original gate or estimate the
performance of a policy that must choose before seeing all outcomes.

The same local check reran the restricted affine CPU experiment
(`benchmark_results/decision-affine-check-20261206/summary.json`): three legal
candidates were timed, none beat the baseline, and `tile-2x8` failed the concrete
correctness gate before symbolic evaluation. The separate CUDA mapping check
(`benchmark_results/decision-mapping-check-20261206/experiment.json`) recorded
180 paired timing rows and collected 12 NCU profiles; all 12 tail correctness
and sanitizer checks passed. Neither run called a planner model.

The experiment index (`python -m routeinfra.evidence.experiment_index --root DIR
MANIFEST ...`) expects a version-1 JSON manifest with `experiment`, `runtime`, `model`,
`device`, `workload`, a full `commit` SHA, `scope` (`measured`, `reanalysis`, or
`simulated`), and a `files` object containing distinct `config` and `raw` files
described by relative `path` and `sha256`. Keep any supplementary receipts in
`files` as well. This verifies artifact integrity, not the truth of manifest
metadata or the fairness of a benchmark comparison.

## Gates for the next experiments

| Track | Comparison and acceptance |
| --- | --- |
| CUDA Graph | Freeze the same-parent menu and capture/replay budget; charge both blind and informed; report Round 0 separately and keep same-action repeats to estimate resolution. No claim of serving throughput. |
| Serving | A/B use the same user-visible symptom and independently measured queue/KV mechanism evidence; cross-run keep/schedule/KV on new workflow families. Distinguish true persistence/recovery from transient stalls, and separately measure positive steady benefit that fails to pay for a real transition. Include calibration exclusions and all holdout failures. |
| Value of information | Use one shared utility and action menu with NoProbe, Blind, Informed, rule-tree and cost-aware non-LLM arms. Match probe budgets for attribution; compare actual decision costs separately for deployment value. Give non-LLM arms equivalent structured workflow features in the DAG-information comparison. |
| Kernel evolution | Freeze four ablations: binary vs. counterexample feedback; single vs. dual oracle; greedy vs. MAP-Elites; with vs. without stepping-stone admission. Pair seeds, keep failed proposals in the budget, and report first verified improvement, held-out speedup, and all verification/measurement costs. Use at least ten paired seeds as the proposed starting protocol, then consider a power analysis before a confirmatory run. |
| Transfer | Revalidate on independently held-out operators and realistic serving/workflow families. Distinguish an archived receipt from a policy update tested on held-out tasks; only the latter could demonstrate learned transfer. |

The current affine path is restricted source-to-dependence validation, not a
general Clang/MLIR/ISL equivalence frontend. NCU comparisons report measured,
matching kernel/metric/unit rows and missing counters; descriptive differences
are not causal attribution or a roofline model. Real-repository HPC/FusionInfer
transfer and live independently attested serving triplets remain evidence gates.

Run the kernel audit with `python -m
routeinfra.research.performance_evolution.ablation_audit H1 RECORDS.json` (or
`H2`–`H4`). The input schema is the `audit` contract; failed proposals retain
their slot, repeated winners do not inflate verified-fast counts, and fewer than
ten matched seeds per task are rejected. The CLI checks the records, not the
independence of the evaluator that produced them.
