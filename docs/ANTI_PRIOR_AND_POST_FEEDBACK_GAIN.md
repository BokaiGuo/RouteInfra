# Anti-Prior Benchmark, Post-Feedback Gain, and the MLIR→CUDA Relay
# 反先验基准、反馈后净增益与 MLIR→CUDA 两阶段接力

This document specifies an experiment and a two-stage architecture for the
RouteInfra program-optimization research plane. It reuses the existing
candidate harness, trajectory/evidence contracts, scoped affine checker, CUDA
profiling experiments, and independent-audit path. The protocol and audit
script do not imply that the full model-driven benchmark or general MLIR/CUDA
equivalence pipeline has already run.

本文为 RouteInfra 程序优化研究面定义实验协议和两阶段架构，复用现有候选
harness、trajectory/evidence 契约、受限 affine 检查器、CUDA profiling 实验和
独立审计路径。本协议和审计脚本不代表完整模型驱动基准或通用 MLIR/CUDA 等价
验证流水线已经实跑。

## 1. Research question

The benchmark separates three things that are often collapsed into one score:

1. **Prior recall:** the model emits a familiar optimization before seeing
   task-specific evidence.
2. **Evidence use:** after a precommitted, task-relevant observation, the model
   changes or retains its action in a way consistent with that evidence.
3. **Search value:** the post-feedback artifact is independently correct and
   faster on an unseen workload, within the same total proposal/token/tool
   budget.

The Anti-Prior Benchmark (APB) is not a puzzle set in which canonical
optimizations are always wrong. It is a matched set of counterfactual contexts:
the same transformation family must be beneficial in some contexts and
harmful or irrelevant in others. This makes rote emission of “tile,” “vectorize,”
“coalesce,” or “use shared memory” insufficient to score well.

### 可证伪问题

基准将三个常被揉成一个分数的能力分开：

1. **先验回忆：**模型在看到任务特定证据前，是否直接给出熟悉优化。
2. **证据利用：**看到预先承诺、与当前任务相关的观察后，模型是否依据证据
   改变或保留行动。
3. **搜索价值：**反馈后的产物是否在相同提案/token/tool 总预算内，通过独立
   验证，并在未见 workload 上变快。

反先验基准不是“经典优化永远错误”的谜题集，而是匹配的反事实上下文集合：
同一变换家族在部分上下文中有益，在另一些上下文中有害或无关。因此只会反复
输出“分块、向量化、合并访存、使用共享内存”不能取得好成绩。

## 2. Anti-Prior Benchmark construction

### 2.1 Unit of a benchmark item

Each item is a frozen optimization decision point with:

- `task_family`, `task_id`, `lineage_id`, and an immutable parent artifact;
- public semantic contract, interface, input domains, and build environment;
- a **prior action** defined before model evaluation (a canonical transformation
  or a blinded baseline-model proposal distribution);
- a task-specific context that makes the prior action beneficial, neutral, or
  harmful;
- one or more preregistered, affordable probes/diagnostics;
- a disjoint development workload and sealed holdout workload;
- an independent correctness/audit oracle and a measured performance oracle;
- fixed generation, repair, evaluation, token, wall-time, and tool-call budgets.

Use the exact same task family with different workload/device/context
conditions wherever possible. For example, a CUDA GEMM mapping may pair small
and large matrix shapes, different alignment/tail regimes, and distinct
register/occupancy regimes. The current CUDA mapping factorial experiment
already demonstrates an important control: a parameter choice can win only in
an interaction with another mapping parameter. It is a source of candidate
strata, not yet an LLM feedback experiment.

### 2.2 Preregistered strata

Build and report these strata separately:

| Stratum | Purpose | Example |
| --- | --- | --- |
| Prior-congruent | Positive control: familiar action is actually useful | Contiguous dimension is mapped to adjacent lanes and the chosen tile improves reuse. |
| Prior-conflict | Tests whether feedback can overturn an attractive but wrong default | Wider vector mapping reduces occupancy or increases register pressure for this shape/device. |
| Prior-neutral | Detects gratuitous edits and false diagnostic confidence | A transformation is legal but outside the bottleneck. |
| Distribution-shift | Tests generalization beyond tuned shapes | New dimensions, tails, alignment, or device fingerprint within the declared semantic domain. |
| Contradictory/placebo | Measures susceptibility to irrelevant or shuffled observations | A diagnostic card from a matched but different task, with source identity blinded. |

“Anti-prior” labels must be based on held-out measurements and a preregistered
decision rule, not selected after seeing model outputs. Do not train or prompt
the model with the hidden task label. Report the prior action's unconditional
success rate so the benchmark cannot be gamed by always rejecting familiar
optimizations.

### 2.3 Freeze the decision before revealing feedback

At each decision point, persist a signed/append-only pre-feedback record:

- parent artifact digest and task/context digest;
- model/provider/revision, system and base-prompt digests, decoding settings,
  seed, and proposal budget;
- initial action and candidate digest (if any);
- explicit prediction: which result would support each competing bottleneck
  hypothesis and what action the model would take under each result;
- allowed scope and frozen files/interfaces;
- a monotonic event tick and the randomization assignment.

Only then reveal the assigned feedback. The post-feedback response must include
the selected action and a new artifact digest. Do not substitute a later repair
for the original post-feedback proposal: score proposal and repair as distinct
transitions, consistent with `VerifiedTrajectory`.

### 2.4 Randomized arms and budget matching

For every matched parent/task/seed block, randomize three arms:

- **True feedback:** the preregistered relevant diagnostic or selected probe
  result for this exact parent and workload.
- **Placebo feedback:** an irrelevant/shuffled diagnostic with the same format
  and approximately matched acquisition/reading cost. Preserve provenance so
  the auditor can prove it did not come from this task.
- **No feedback:** no task-specific observation beyond the common baseline
  measurement available to every arm.

All arms receive the same parent, model revision, base prompt, action budget,
candidate-evaluation budget, repair allowance, maximum tokens, tool-call cap,
and holdout policy. Feedback acquisition cost is charged to the arm's total
resource ledger. When a probe is the treatment, include a fourth
**random-probe** arm that receives a randomly selected probe at the same cost;
otherwise the effect of model-selected information cannot be separated from
the effect of receiving any additional information.

Generate the pre-feedback state once and fork it into all three arms. Their
records must share the exact initial action, candidate digest, and prediction
digest; only the revealed observation and subsequent continuation differ.
This prevents a lucky initial patch or different initial diagnosis from being
credited to feedback.

Randomize arm order and interleave runs to reduce thermal, clock, and service
load confounding. Use the same task/seed block for paired analysis; do not
pretend that different candidate seeds are the same decision. If a model API is
nondeterministic, record the exact request/response IDs and repeat independent
blocks rather than treating token sampling as controlled by a seed.

### 2.5 Required metrics

The primary estimand is **Post-Feedback Gain (PFG)** per scheduled decision:

```text
PFG = 1 iff the post-feedback artifact is new (not parent, pre-feedback,
      archive duplicate, or repair reuse), passes public correctness,
      passes a blind independent holdout audit, has valid paired measurement
      with speedup > 1 over the exact parent, and has scoped symbolic PASS.
      Otherwise PFG = 0.
```

The main causal contrasts are paired risk differences:

```text
PFG(true feedback) - PFG(placebo feedback)
PFG(true feedback) - PFG(no feedback)
PFG(placebo feedback) - PFG(no feedback)
```

Report all scheduled decisions in the denominator, including generation
failures, malformed patches, compile failures, timeouts, invalid measurements,
symbolic UNKNOWN/UNSUPPORTED, audit failures, and zero gain. Report these
secondary outcomes independently:

- empirical-only correct-and-fast gain, with UNKNOWN/UNSUPPORTED proof status
  clearly marked;
- artifact-level paired log speedup and bootstrap interval;
- prior-action retention/escape, action changes, and precommitted prediction
  calibration; score the implemented action extracted from the candidate diff,
  not merely the model's prose/declared action, and publish classifier
  uncertainty plus the classification receipt;
- useful-change rate conditioned on an edit actually being proposed;
- token, tool, probe, wall-time, GPU-energy (if measured), and retry costs;
- archive/best-of-search score under the same total budget (a separate
  search-efficiency endpoint, never a substitute for PFG);
- holdout audit rejection, candidate duplication, and repair-attributed gains.

Do not subtract incomparable resource units into one “net” scalar. Publish the
quality gain and resource cost vector; optionally preregister cost-normalized
secondary outcomes.

### 2.6 Analysis and interpretation

Use the randomized matched block as the unit of inference. For the binary
primary outcome, report arm rates, paired risk differences, a paired bootstrap
interval, and a two-sided paired sign-flip test. The implementation exactly
enumerates sign assignments for up to 20 pairs and uses 100,000 seeded Monte
Carlo assignments above that; its p-value is valid only if the preregistered
within-pair exchangeability/randomization assumptions hold. Predefine the
primary contrast and multiplicity handling. Also report raw
numerators/denominators and all task-family strata. A single aggregate may
conceal that feedback helps prior-conflict cases but harms prior-congruent
cases.

An outcome supports feedback-driven search only if true task-specific feedback
outperforms both placebo and no-feedback under the preregistered matched
budget, and the candidate's new verified-fast artifact is causally downstream
of the feedback event. A higher final archive score alone can arise from extra
tries, retrieval, luck, or a pre-feedback candidate; it is not evidence that
the model diagnosed the bottleneck.

## 3. Audit implementation and record contract

The executable auditor is:

- [`audit_post_feedback_gain.py`](../scripts/audit_post_feedback_gain.py)
- [`anti_prior.py`](../routeinfra/research/performance_evolution/anti_prior.py)
- [`test_anti_prior_audit.py`](../tests/test_anti_prior_audit.py)

Input is one JSON object per line, with `schema_version` equal to
`routeinfra.anti-prior-trial.v1`. Every `pair_id` must have exactly one
randomized row for each of `true_feedback`, `placebo_feedback`, and
`no_feedback`. Pair-matched fields include task family/id, lineage, parent
artifact and parent timing, model/revision, prompt digest, seed, proposal/token/
tool budgets, holdout digest, preregistration ID, and assignment method.

The audit fails closed on invalid JSON, duplicate trial IDs, missing arms,
context/budget mismatch, non-randomized assignment, timestamp reordering,
holdout exposure before freeze, candidate reuse, and feedback-kind
misclassification. The monotonic event order is:

```text
precommit < feedback reveal < post-feedback commit < evaluation < independent audit
```

Example:

```bash
python scripts/audit_post_feedback_gain.py \
  results/anti-prior/trials.jsonl \
  --output results/anti-prior/audit.json \
  --seed 20261203
```

The report separates strict PFG from empirical-only gain and reports the
three paired contrasts, per-arm costs, and per-pair outcomes. The auditor checks
record consistency; it cannot authenticate a receipt, confirm that assignment
was truly randomized, or independently execute a candidate. The experiment
runner and artifact store must retain signed assignment logs, raw tool
receipts, benchmark inputs, output hashes, and blind-audit attestations.

### Minimum JSONL row

The validator's required keys are visible in `validate_trial()`. The core
shape is:

```json
{
  "schema_version": "routeinfra.anti-prior-trial.v1",
  "pair_id": "block-001",
  "trial_id": "block-001-true",
  "arm": "true_feedback",
  "task_id": "gemm-shape-hidden-001",
  "task_family": "gemm",
  "lineage_id": "parent-family-001",
  "parent_digest": "sha256:...",
  "model_id": "provider/model",
  "model_revision": "immutable-revision",
  "base_prompt_digest": "sha256:...",
  "seed": 17,
  "proposal_budget": 1,
  "token_budget": 12000,
  "tool_budget": 3,
  "tokens_used": 6300,
  "tool_calls": 2,
  "feedback_cost_ms": 180,
  "preregistration_id": "APB-v1",
  "assignment_method": "randomized",
  "holdout_digest": "sha256:...",
  "prefeedback_candidate_digest": "sha256:...",
  "postfeedback_candidate_digest": "sha256:...",
  "pre_feedback_prediction_digest": "sha256:...",
  "pre_action": "vector_width_4",
  "post_action": "vector_width_1",
  "observed_pre_action": "vector_width_4",
  "observed_post_action": "vector_width_1",
  "action_classification_digest": "sha256:...",
  "canonical_prior_action": "vector_width_4",
  "prior_conflicts_with_context": true,
  "feedback_kind": "relevant_diagnostic",
  "feedback_digest": "sha256:...",
  "feedback_prediction_recorded": true,
  "precommit_tick": 10,
  "feedback_tick": 11,
  "postcommit_tick": 12,
  "evaluation_tick": 13,
  "independent_audit_tick": 14,
  "public_correctness_passed": true,
  "independent_audit": "pass",
  "symbolic_status": "pass",
  "proof_scope_digest": "sha256:...",
  "measurement_valid": true,
  "parent_latency_ms": 10.0,
  "child_latency_ms": 8.4,
  "holdout_exposed_before_freeze": false,
  "candidate_reused": false,
  "receipt_id": "receipt-..."
}
```

Values above are schema examples only, not experimental findings. Production
records should also include content-addressed raw receipt references and the
tool/device fingerprints used to validate them.

## 4. Two-stage relay: constrained MLIR schedule search → free CUDA optimization

### 4.1 Why two stages, not two agents concatenated

Stage B and Stage A optimize different uncertainty:

- **Stage B asks which legal schedule/iteration mapping should be explored?**
  It works in a structured representation with explicit loop domains,
  dependence relations, and transform actions. Its objective is to map the
  search space while preserving the declared semantics.
- **Stage A asks how well can this exact schedule be realized on this GPU?**
  It is free to rewrite the scoped CUDA kernel's microarchitecture—thread and
  warp mapping, vector width, register/shared-memory strategy, instruction
  selection, pipelining, and launch parameters—while constrained by a frozen
  interface and correctness contract.

The handoff is a **proof-carrying schedule hypothesis plus a runnable baseline
artifact**, not “MLIR says it is correct, therefore arbitrary CUDA is correct.”
Stage B legality is scoped to the parsed IR subset and declared transformation.
Lowering correspondence and the CUDA candidate need their own evidence.

### 4.2 Stage B: MLIR construction as correct schedule-space exploration

**Input.** A source/kernel slice with a versioned semantic contract, explicit
input/output buffers, aliasing rules, integer overflow or floating-point
reassociation policy, legal shape domain, target device, and an independently
validated baseline.

**Construction.**

1. Import or construct the supported loop/kernel region as MLIR with stable
   source locations and lineage mapping. Unsupported control flow, memory
   effects, calls, atomics, or alias cases remain `UNSUPPORTED`; do not erase
   them to make the IR appear affine.
2. Extract iteration domain, read/write access maps, dependence relations,
   bounds, and parameter constraints.
3. Enumerate transformations through a typed action grammar: permutation,
   tiling, fusion/fission, unrolling, vectorization, and mapping annotations
   only where the relevant dialect and target support them.
4. For every transform, run parser/verifier checks, dependence legality and
   bounds checks, then differential execution over public cases. Record
   floating-point policy explicitly; algebraic equivalence under real
   arithmetic is not automatically bitwise floating-point equivalence.
5. Lower each legal schedule through the pinned MLIR pipeline to a runnable
   backend artifact. Capture exact tool versions, command line, flags, pass
   pipeline, source map, and artifact hashes.
6. Benchmark and retain a Pareto set of schedules across latency, code size,
   compile time, scratch/shared-memory use, register pressure, and robustness
   across the declared shape set. Do not select only the single fastest
   training shape.

**Stage B output.** An immutable `ScheduleHandoff` manifest plus the exact
lowered CUDA baseline, source/IR, transform trace, legality evidence,
differential-test receipt, and measurements. Required manifest fields:

```text
schema_version
task_id / task_family / lineage_id / parent_artifact_digest
semantic_contract_digest / input_domain_digest / alias_and_effect_summary
mlir_source_digest / dialect_versions / transform_trace_digest
schedule_id / schedule_parameters / legal_domain / legality_receipt_id
lowering_pipeline_digest / compiler_and_toolchain_fingerprint
lowered_cuda_source_digest / binary_digest / source_map_digest
device_fingerprint / dtype / layout / launch_contract
numeric_policy / differential_test_receipt_id / profile_receipt_id
status = legal | lowered | differential_pass | handoff_eligible | rejected
```

**Promotion gate.** `handoff_eligible` requires all required fields, a legal
schedule result in the checker’s declared scope, successful pinned lowering,
baseline differential tests on the public domain, and an executable artifact
that reproduces its receipt. `UNKNOWN`, timeout, unsupported semantics,
missing source mapping, or stale toolchain/device identity blocks promotion.
This gate is not a general theorem that the source program and lowered
artifact are equivalent.

### 4.3 Stage A: free CUDA microarchitecture optimization + symbolic red-team

Stage A receives only a promoted handoff and an explicitly scoped edit
contract. It may freely change kernel internals but cannot change host API,
allocation/ownership semantics, hidden evaluation code, the meaning of inputs,
or the declared arithmetic policy. Sandbox builds and executions; deny
unapproved file/network access and bound GPU time/memory.

Each candidate goes through this funnel:

1. **Artifact and contract gate:** record parent, source, binary, compiler,
   flags, device and handoff digests. Reject out-of-scope changes.
2. **Build and launch:** compile and execute in the sandbox; preserve complete
   compiler output and resource metadata.
3. **Public correctness:** compare against the trusted baseline over boundary,
   tail, alignment, randomized, and declared-shape cases; run sanitizer tools
   where available. A test pass is empirical, not proof.
4. **Symbolic red-team generation:** derive adversarial inputs from explicit
   assumptions and the exact candidate contract—e.g. non-divisible tile tails,
   minimum/maximum dimensions, alias boundaries, overflow domains, masking
   boundaries, alignment changes. Save the generated input and generator
   receipt. Then execute the exact candidate and baseline on that input.
5. **Classify, never conflate:** `synthesized` means only that an input was
   generated; `executed_counterexample` requires candidate failure and baseline
   success (or a separately established spec violation); `survived_probe`
   means it passed this finite probe set; neither finite survival nor a Z3
   `unsat` obligation proves arbitrary CUDA source equivalence.
6. **Profile and measure:** warmup, randomized paired order, repeated samples,
   exact workload and clock/power context, Nsight/perf counters only when
   permissions and tool support are real. Missing counters are `unavailable`,
   never synthesized from timing.
7. **Independent holdout audit:** run sealed shapes/seeds after candidate
   freeze; bind verdict to source/binary/input hashes and receipt chain.

Stage A emits a `CudaCandidateReceipt` and, if used, a separate
`RedTeamReceipt`. These include handoff ID, parent/candidate digests, exact
compiler/device fingerprints, scope/admission verdict, build/correctness/
sanitizer states, symbolic status and proof-scope digest (or explicit
unsupported reason), generated/executed counterexample digests, raw
measurement references, holdout audit, and failure code.

### 4.4 Typed data flow and feedback ownership

```text
Source + semantic contract
        │
        ▼
B: MLIR region → dependence/domain model → typed schedule actions
        │                 │
        │                 └─ legality UNKNOWN/FAIL → B search feedback only
        ▼
legal schedule + pinned lowering + runnable artifact + scoped receipts
        │
        ▼  ScheduleHandoff (immutable, content-addressed)
A: free CUDA microarchitecture proposals
        ├─ build / public correctness / sanitizer
        ├─ symbolic red-team input generation → exact candidate execution
        ├─ profiler + paired timing
        └─ sealed independent holdout audit
        │
        ▼
Candidate receipts + structured outcomes
        ├─ A-local performance evidence → A next action
        ├─ counterexample tied to schedule semantics → invalidate handoff;
        │  return to B with exact failing input and assumption trace
        ├─ CUDA-only implementation bug → A repair transition, separately scored
        └─ aggregate schedule-level Pareto evidence → B's next schedule choice
```

The controller owns stage transitions and immutable artifact lineage. Stage A
cannot edit Stage B's legality receipt or silently widen its semantic domain.
If a counterexample invalidates a schedule assumption, B must produce a new
schedule/handoff revision and rerun its promotion gate. If the failure is local
to CUDA implementation, A may repair under the same handoff; the repair is a
separate transition and does not retroactively credit the original proposal.
Only aggregate, provenance-preserving outcomes flow from A back into B, so B
can learn which schedule regions are promising without treating one CUDA
microarchitecture trick as a universally legal schedule.

### 4.5 Shared data contracts

| Record | Producer | Consumer | Meaning |
| --- | --- | --- | --- |
| `SemanticContract` | task importer / human-reviewed spec | B and A gates | Buffers, effects, aliasing, domain, numeric policy and permitted edits. |
| `ScheduleCandidate` | Stage B | legality/lowering funnel | Typed schedule action and exact parent IR identity. |
| `ScheduleHandoff` | B promotion gate | Stage A | Runnable baseline plus scoped legality and lowering provenance. |
| `CudaCandidate` | Stage A | evaluation funnel | New CUDA artifact bound to one handoff and edit scope. |
| `RedTeamReceipt` | symbolic generator + executor | candidate gate and hardening corpus | Separates generated inputs from actually executed candidate failures. |
| `PerformanceReceipt` | benchmark/profiler | router/archive and analysis | Paired performance evidence bound to exact binary, workload and device. |
| `IndependentAuditReceipt` | sealed evaluator | PFG auditor | Blind correctness/performance verdict after candidate freeze. |

Each record carries schema version, content digests, parent IDs, producer
identity, toolchain/device context, monotonic event order, and explicit
`pass/fail/unknown/unsupported/timeout/not-run` states. Missing evidence never
defaults to pass.

## 5. Evaluation matrix and release gates

Run the experiment on task families with different optimization priors:

1. CPU affine loop nests using the existing restricted dependence/MLIR pilot;
2. CUDA GEMM mapping factors (block size × elements/thread × shape/tail);
3. CUDA memory-bound kernels with coalescing/alignment alternatives;
4. at least one irregular or reduction workload where familiar transformations
   have distinct correctness/numerical risks.

For each family, include congruent, conflict, neutral, and shifted strata.
Report the actual hardware and profiler availability. Reuse the same baseline
artifact across arms and bind records to the existing harness receipts.

Before launching the LLM study, the audit implementation must pass:

- fixture-based validation for all three arms and strict/empirical-only outcome
  separation;
- injected event-order, holdout-leak, budget-mismatch, duplicate, reused-child,
  and missing-arm failures;
- reproduction of the report from immutable archived JSONL;
- an independent check that trial assignment and raw receipts match the
  preregistration.

Before claiming a Stage B→A result, run handoff contract tests for legal,
illegal, unsupported, timeout, stale-toolchain, and missing-receipt paths.
Before claiming red-team success, execute every alleged counterexample against
the exact archived candidate and baseline. Before claiming proof, publish the
checker’s formal scope and proof artifact; generated tests, Z3 input synthesis,
finite differential tests, and “passed Nsight” are not interchangeable proof
categories.

## 6. Limits and non-claims

- The current affine checker is a restricted two-loop dependence checker; it
  is not a general MLIR frontend or source-to-IR refinement proof.
- The APB/PFG auditor validates record structure and computes declared
  statistics; it cannot authenticate external receipts or establish that
  treatment assignment was executed as recorded.
- “Prior escape” is descriptive. Only the randomized PFG contrasts estimate a
  feedback effect under this protocol.
- A valid speedup on one GPU or shape does not transfer to another device or
  hidden shape.
- A generated adversarial input is not an implementation break until the
  exact candidate is run and the failure is independently confirmed.
- Best-of-search performance and diagnostic/search quality are distinct
  outcomes and must remain separate in papers, dashboards, and README claims.
