# Hierarchical Neuro-Symbolic Program Optimization

## Research thesis

RouteInfra treats optimization as one coupled process with two search scales,
not as two adjacent tools:

> A macro planner searches semantics-preserving program structures over long
> horizons; a micro optimizer explores hardware-specific implementations
> underneath a chosen structure; evidence from the complete micro search
> supplies terminal value to the macro planner, while adversarial tests harden
> the executable contract used by both.

This is an extension of RouteInfra's program-optimization research workbench.
It reuses its candidate identities, artifact hashing, isolated evaluation
funnel, scoped affine dependence checks, SQLite receipts, search/archive
contracts, held-out audit, and evidence-gated trajectory/training pipeline.
It does not replace the serving, KV, scheduler, or Program OS work.

## The two views and their coupling

### Macro: verified-by-construction planning

The macro search space is a typed transformation language over a structured
program representation. Actions such as tiling, interchange, fusion, skewing,
and data-layout conversion are accepted only when their preconditions hold.
Where the transformation preserves the declared semantics by construction,
the checker validates the transformation contract and its dependence/bounds
obligations; it does not pretend to prove unrelated generated source.

The macro state includes the structured IR/schedule, the transformation
lineage, the declared workload, and available normalized hardware evidence.
Planning is long-horizon: a valid intermediate state is retained and may be
selected even if its current measured latency is worse than its parent.

For a rollout \(\tau\), the hindsight target for state \(s_t\) is the maximum
verified terminal log-speedup observed among its descendants:

\[
  y_t = \max_{k \ge t,\; k\text{ independently verified}}
        \log(\operatorname{speedup}(s_k)).
\]

The Microarchitecture-Conditioned Potential model (M-PRM) estimates this
continuation value from structured state features and measured device
diagnostics. Dense shaping uses
\[
  r_t^{\mathrm{shape}} = \gamma V(s_{t+1}) - V(s_t).
\]
This is only policy-invariant under the usual assumptions (a fixed potential,
appropriate terminal handling, and a compatible discounted objective).
Learned potentials, incomplete rollouts, selection bias, and noisy hardware
measurements can violate those assumptions; terminal verified performance
remains the primary objective.

### Micro: adversarial falsification of implementations

After macro structure is selected and lowered, the micro search can use
hardware-specific code and transformations not represented by the macro IR.
The adversarial verifier is a falsifier, not a universal equivalence prover:
it targets explicit implementation assumptions (bounds, alignment, vector
tails, numerical ranges, synchronization, and race-sensitive launch
configurations), runs synthesized or mutated cases, and preserves every
counterexample with its candidate and receipt identity.

The current reusable falsification primitive synthesizes the smallest bounded
integer that violates a declared vector-width divisibility assumption. The
result is a candidate test input. Only running it against the exact candidate
and reference can classify it as a counterexample. A successful finite test
campaign is not a proof of arbitrary CUDA/C++ correctness.

When an exact candidate fails, the case is content-addressed and added to the
hardening corpus. Subsequent candidates are evaluated against the hardened
corpus. The original and repaired candidates remain separate transitions;
credit for a repaired result belongs to the repair transition.

### The coupling contract

The macro planner emits a versioned structural plan and lowering identity.
The micro optimizer receives that plan, its declared semantics, and its
evidence scope. It may not silently change the macro semantics. The complete
candidate identity binds:

- source/IR and macro-plan digests;
- micro implementation and compiler/toolchain context;
- declared input domain and proof/test scopes;
- public, adversarial, sanitizer, and independent audit outcomes;
- measured performance and device fingerprint.

Only the terminal result of the coupled plan is eligible to supervise macro
continuation value. A macro candidate with a successful proof but an
unverified micro implementation is not a positive terminal example. A
component-level receipt does not stand in for a receipt for the complete
composition.

## Implemented reusable research contracts

`routeinfra.research.performance_evolution.hierarchical` adds:

- immutable `MacroTransition` records with run/lineage, state features,
  action, verification gate, terminal speedup, and receipt identity;
- hindsight future-best terminal-value labels that never cross run boundaries;
- deterministic lineage-grouped train/validation/test assignment;
- a scikit-learn ExtraTrees M-PRM with explicit feature-width checks;
- potential-based shaping reward calculation;
- bounded Z3 synthesis for vector-tail/alignment counterexample candidates;
- idempotent, content-addressed hardening-case append records.

These contracts compose with existing:

- `LocalResearchHarness` for build, differential correctness, scoped symbolic
  checks, paired profiling, and integration gates;
- `affine_dependence.py` for the supported static 2-D affine RAW subset;
- `SQLiteResearchStore` for immutable receipts/events;
- `MAPElitesArchive` and `PerformanceEvolution` for quality-diverse parent
  selection and structural-step incubation;
- `VerifiedTrajectory`, grouped dataset splitting, and hard-gated online
  reward callbacks for training-data curation.

No training run, broad CUDA symbolic frontend, race-proof system, or claim of
general CUDA/C++ equivalence follows merely from these contracts. The previous
three-seed local-model experiments remain CPU affine-schedule experiments and
are reported separately in
[`DUAL_ORACLE_SCALING_EXPERIMENT.md`](DUAL_ORACLE_SCALING_EXPERIMENT.md).

## End-to-end experimental protocol

The research claim must be tested with a coupled factorial experiment rather
than by comparing only final best scores.

### Factors

1. **Macro planning:** greedy immediate reward; archive/search without
   continuation value; hindsight-trained M-PRM planner.
2. **Micro feedback:** public tests only; public tests plus adversarial
   falsification; public tests plus falsification and structured hardware
   diagnosis.
3. **Search budget:** candidate-evaluation, model-token, wall-time, tool, and
   device-time budgets are all reported. Candidate-count matching alone is
   not total-cost matching.
4. **Task families:** at least three distinct program families, with workload
   shapes and lineages split before fitting M-PRM or selecting policies.

### Primary measurements

- probability of producing an independently audited, correct faster result;
- verified-fast yield per candidate, token, tool-second, and device-second;
- public-pass / adversarial-fail gap and cumulative hardening cases;
- terminal speedup and full workflow time, including macro transforms and
  micro implementation costs;
- intermediate slowdowns followed by verified terminal gains;
- M-PRM value calibration and ranking quality on held-out lineages;
- test-suite growth, red-team counterexample yield, and candidate regressions;
- sanitizer/race-check outcomes where the candidate uses GPU concurrency.

Report every scheduled proposal, including invalid action, build failure,
timeout, unknown verifier result, red-team failure, and measurement failure.
Never treat `UNKNOWN`, `UNSUPPORTED`, or timeout as a pass.

### Experimental arms and ablations

The coupled evaluation includes:

- macro planner only, with safe lowering and ordinary tests;
- micro optimizer only from a fixed baseline, with adversarial hardening;
- coupled macro + micro, without M-PRM;
- coupled macro + micro + M-PRM;
- coupled macro + micro + M-PRM + adversarial hardening;
- counterfactual ablations removing hardware conditioning, hindsight labels,
  structural-step incubation, and adaptive red-team feedback.

An equal-cost random probe/control is required whenever one arm receives
additional measurements. A held-out auditor must be blinded to search arm and
must test every unique selected artifact. A known counterexample inserted
into the training prompt is not counted as a newly discovered red-team case.

## Evidence and security boundaries

- Macro proof receipts are scoped to the exact transformation language,
  domains, dependence relations, and lowering contract they check.
- Dynamic tests and sanitizers provide evidence for tested cases only.
- Symbolic red-team success means a counterexample was found; no finite
  red-team campaign proves correctness.
- Hardware counters are evidence about a measured execution, not a unique
  causal explanation of a bottleneck.
- Raw CUDA/PTX execution must occur in an isolated evaluator with strict
  resource limits. A model completion never supplies its own build, test, or
  benchmark command.
- Do not persist raw prompts or private chain-of-thought. Store structured
  hypotheses, actions, measurements, counterexample digests, and receipts.
- Promotion to training requires exact artifact binding, independent audit,
  and lineage-disjoint splits. Repairs are separately attributed.

## Current experiment status and next execution gate

The local environment has an RTX 5060 Ti, CUDA 13.0 `nvcc`, Nsight Compute,
Compute Sanitizer, a local Qwen2.5-Coder model, and the existing CPU affine
research harness. The previous affine LLM cohorts are useful for debugging
candidate generation and feedback presentation, but do not test GPU red-team
performance or the coupled macro/micro hypothesis.

The new M-PRM and adversarial-input contracts have unit tests. Before any
combined-result claim, the next end-to-end run must:

1. use the existing affine planner as macro front end and lower its selected
   schedule into a bounded CUDA kernel family;
2. run exact candidate artifacts through dynamic differential tests,
   synthesized boundary cases, Compute Sanitizer, and GPU profiling;
3. collect multiple macro rollouts per task lineage, train M-PRM only on
   train lineages, and evaluate continuation-value ranking on held-out
   lineages;
4. compare the coupled ablation arms under candidate-, token-, and
   device-time accounting;
5. publish raw append-only receipts and analyzer-generated tables/figures.

Until those gates are run, this document defines the coupled method and
experimental contract; it does not claim that the combined GPU experiment has
already succeeded.
