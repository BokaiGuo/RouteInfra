# Agentic Serving Benchmark Strategy

## Decision

RouteInfra should use **XPerf agentic trace replay as the target primary
serving benchmark**, with the RouteInfra intervention/audit protocol layered
on top. The benchmark measures complete agentic execution graphs rather than
isolated `generate()` calls; the research intervention asks whether measured
feedback changes the next experiment or orchestration decision for the better.

As of 2026-12-05, the XPerf paper describes trace collection, execution-graph
construction, workload synthesis, replay, and serving/GPU profiling, but its
public paper still says the implementation will be open-sourced. A GitHub
repository search for “XPerf agentic serving” returned no repository, and no
downloadable trace package was verified for this plan. Treat XPerf as the
target benchmark, not as a dependency that is already available.

Source pointers: [XPerf paper](https://arxiv.org/abs/2608.20370);
[MLCommons Edge Agentic reference](https://github.com/mlcommons/endpoints/tree/main/examples/11_Edge_Agentic_Example);
[MLPerf Inference repository](https://github.com/mlcommons/inference).

## Benchmark roles

| Layer | Benchmark / harness | What it can establish | What it cannot establish |
|---|---|---|---|
| Controlled mechanism study | Existing RouteInfra paired CUDA Graph shape-trace experiments | Whether a narrowly scoped measurement changes a Graph capture/residency/fallback decision under controlled conditions | Agentic-serving benefit or general serving performance |
| Runnable agentic pilot and standardized external check | MLPerf Inference v6.1 Edge Agentic recorded coding replay | Reproducible single-stream agentic-coding trajectory replay against an OpenAI-compatible server, with an inline checker | XPerf-like configurable concurrent arrivals, arbitrary execution-graph synthesis, or causal value of feedback by itself |
| Target primary serving benchmark | XPerf agentic trace replay, once code and permitted traces are publicly obtainable | Trace-family-held-out feedback interventions over complete agent/tool dependency graphs and serving load patterns | Whether LLM feedback caused a gain unless paired intervention arms and full decision-cost accounting are added |
| Kernel-only supplementary benchmark | FlashInfer-Bench | Correctness-gated kernel changes on serving-derived kernel workloads | Workflow-level orchestration value or agentic serving net benefit |
| Load-generation / service adapter | Existing paced vLLM HTTP runner; later vLLM/SGLang adapters | Controlled server execution, open-loop arrivals, and per-request measurement | A benchmark in its own right; current local synthetic prompt traces are not production agent traces |

The MLPerf Agentic workload is an interim runnable starting point, not a
drop-in substitute for XPerf. Its v6.1 performance phase is single-stream
replay of recorded agentic-coding trajectories; its gated accuracy phase is
single-turn function-calling, and optional multi-turn accuracy runs are not
gated. Keep performance replay and accuracy results separate in reports.

## RouteInfra intervention protocol

### Experimental unit and holdout

- The independent unit is a complete trace, workflow, or trace family—not an
  individual LLM call, token, request, or repeated timing sample.
- Split by workflow/trace family before calibration. Keep all siblings,
  derived arrival schedules, and replay variants of a family in one split.
- Freeze model revision, tokenizer, server/runtime versions, hardware,
  execution action menu, trace bytes, tool durations/results, arrival process,
  SLOs, and cost model before evaluation.
- Replay recorded input token IDs and, where the harness supports it, recorded
  output tokens to stabilize control flow. Report whether output forcing was
  enabled; do not claim the agent policy itself was evaluated when outputs
  were forced.

### Arms

1. **Parent/default:** retain the incumbent execution plan.
2. **Deterministic tuner:** strongest frozen cost-aware non-LLM policy, calibrated
   on disjoint trace families.
3. **Blind-feedback LLM:** same model, parent state, first probe, action menu,
   and call budget as the visible arm; replace measured feedback with a
   token-matched neutral observation.
4. **Visible-feedback LLM:** expose the actual probe receipt and allow one
   bounded next decision.

Use paired replay seeds and balanced run order. Do not count a probe or
confirmation run as an independent workflow. The forced-probe feedback
comparison estimates the information effect; a separate equal-wall-clock
operational comparison decides whether buying model calls and probes is
worthwhile. Do not merge those estimands.

### Decision and cost receipts

Each decision receipt binds:

- trace-family and immutable trace digest;
- parent execution plan and authorized `ExecutionAction` scope;
- `OperatorVariant` fixed for that comparison;
- candidate `ProbeAction` and measurement context;
- pre-feedback choice, post-feedback choice, and whether they differ;
- stated falsifiable condition that would reverse the choice;
- probe, model, confirmation, transition, and serving costs, separately;
- correctness, SLO, memory, and independent held-out results;
- rejection, timeout, invalid response, and failed transition outcomes.

Report at least:

- **behavioral PFG:** whether feedback changed the next action in a direction
  supported by the independent outcome;
- **service net benefit:** complete-workflow latency/resource benefit on
  untouched families, minus online decision, probe, and transition costs under
  an explicitly stated common accounting unit;
- **research overhead:** confirmation and instrumentation costs, separately
  from costs required by a deployed policy;
- task success/correctness, workflow completion latency, TTFT/ITL where
  applicable, throughput, peak memory, queueing, and tool-wait time.

Correctness and frozen SLOs are hard gates. An average-latency gain cannot
cancel a correctness failure or tail-SLO violation. Do not convert model-call
wall time to GPU-seconds unless the model's resource placement and conversion
are actually measured.

## Execution sequence

### Stage 0 — availability and compatibility gate

- Recheck the XPerf repository, license, trace redistribution terms, supported
  server API, instrumentation requirements, replay controls, and exact
  revision.
- If code is still unavailable, record the check date and keep XPerf as a
  pending target; do not recreate or infer its traces from paper examples.
- Pin the MLCommons `endpoints` repository revision and
  `examples/11_Edge_Agentic_Example/` configuration, then verify
  its download and hardware requirements before the first run.

### Stage 1 — MLPerf-backed adapter pilot

- Reuse the existing vLLM HTTP process manager and request accounting where
  the APIs match; add an adapter for the MLPerf recorded replay rather than
  rewriting the benchmark driver.
- First run the unmodified replay against a fixed OpenAI-compatible endpoint.
- Verify trajectory completion, tool/turn ordering, input/output token
  constraints, server health, and benchmark-provided checks.
- Record baseline-only results. This validates adapter fidelity, not a
  feedback-search claim.
- Determine whether the replay exposes stable points to apply RouteInfra
  probes/actions. If the benchmark does not expose enough concurrency or
  intervention points, keep it as external validation and do not force it
  into the primary causal experiment.

### Stage 2 — XPerf primary experiment

- Import XPerf traces through a versioned RouteInfra trace adapter; preserve
  dependency edges, tool durations, exact token sequences, and trace lineage.
- Begin with one fixed serving engine/model and a small, preregistered
  orchestration menu. Keep the kernel/operator fixed.
- Validate replay fidelity and measurement overhead before enabling any LLM
  arm.
- Run the four arms above on untouched trace families. Require a held-out
  family where at least one safe profitable and one safe unprofitable action
  exist; otherwise report that the workload is non-discriminating.
- Only after the feedback effect is established, add active-probe selection,
  SPARK-style factor-then-action selection, history/archive, and vLLM/SGLang
  cross-engine replications as separate ablations.

### Stage 3 — external validity

- Use MLPerf Inference v6.1 Edge Agentic as standardized external validation,
  reporting its prescribed performance and accuracy tracks separately from
  RouteInfra's causal-feedback metric.
- Use FlashInfer-Bench only for a later kernel/operator study; do not combine
  kernel leaderboard scores with whole-workflow net benefit.

## Current RouteInfra status and next gate

- The existing CUDA Graph shape-trace experiments remain a controlled
  mechanism line. Their results do not establish agentic-serving benefit.
- `scripts/run_vllm_paced_graph_feedback.py` is reusable as a real HTTP serving
  adapter and open-loop load tool, but its present local experiment uses
  synthetic prompt-length traces, one local model, and one GPU. It is not an
  agentic workflow replay.
- `scripts/run_cuda_action_feedback_trace.py` is a CUDA Graph mechanism pilot;
  its synchronous GPU execution and reconstructed request timing are not a
  substitute for a production request scheduler.
- The [pinned Edge Agentic smoke](EDGE_AGENTIC_REPLAY_SMOKE.md) initially found
  that the Ollama endpoint exceeded the completion limit. A separate llama.cpp
  GPU replay passed the request, tool-wait, recorded tool-history, and prompt
  count checks for all 27 turns, but still scored zero on the upstream inline
  tool-action checker. Do not start feedback arms until behavioral correctness
  and measurable action opportunity are demonstrated.
