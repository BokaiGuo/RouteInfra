# CUDA feedback-presentation experiment
# CUDA 反馈呈现方式实验

## First-principles question

The 2026-12-03 CUDA factorial established that the effect of items/thread
depends on threads/block. That is a hardware result, not evidence that an LLM
can infer the interaction. The next question is narrower:

> Given the same parent, the same measured probe, the same model, one
> pre-feedback commitment, and one post-feedback proposal per condition, does
> adding raw NCU data—and then an uncertainty-aware interpretation of those
> same counters—improve selection on unseen sizes?

This avoids crediting the model for a manually discovered winning mapping. It
also tests whether interpretation adds value beyond raw counters, rather than
confounding that comparison with extra attempts.

## Preregistered exploratory protocol

Runner: [`run_cuda_feedback_presentation.py`](../scripts/run_cuda_feedback_presentation.py)
Tests: [`test_cuda_feedback_presentation.py`](../tests/test_cuda_feedback_presentation.py)
Source measurements:
[`CUDA_MAPPING_FACTORIAL_EXPERIMENT.md`](CUDA_MAPPING_FACTORIAL_EXPERIMENT.md)

- **Task:** choose one of 12 already compiled mappings for the uint32
  elementwise transform. No free-form source generation occurs in this
  experiment.
- **Fixed parent:** one item/thread, 128 threads/block (the strong search-size
  baseline).
- **Local control:** one item/thread, 64 threads/block.
- **Common probe:** two items/thread, 64 threads/block. The observed probe is
  faster than its same-block local control, yet slower than the fixed parent.
  The task therefore tests whether a local win is incorrectly generalized.
- **Training evidence:** the existing 1,048,576-element measurement and NCU
  profiles for exactly those two mappings. No holdout timing or result is put
  in the model prompt.
- **Arms:** (A) paired timing only; (B) identical timing plus raw NCU fields;
  (C) identical timing and NCU plus a structured card that states the local
  contrast, warns that occupancy/counter correlation does not establish cause,
  and explicitly preserves uncertainty.
- **Matched decisions:** one pre-feedback model response is frozen and shared
  across all three continuations within each block. Each continuation gets one
  call and the same output-token cap; arm order is randomized. Post-feedback
  responses must cite a concrete observation and state whether the selected
  mapping changed. Prompt-token counts and latency are recorded because
  feedback presentations differ in input length.
- **Model:** local Ollama `qwen2.5-coder:7b`, with immutable model digest saved.
- **Fresh holdouts:** two odd input sizes are drawn from a seeded range only
  after the model decisions are frozen. Their values are not included in
  prompts. The same compiled binary checks exact outputs while timing all 12
  mappings in randomized order.
- **Primary outcome:** decision-level PFG per arm/block is one only if the
  post-feedback choice improves at least 2% over the shared pre-feedback
  choice on the paired geometric mean over both hidden sizes (95% bootstrap
  lower bound), and is non-inferior to the fixed parent within 2% at each
  hidden size. A separate metric counts newly faster-than-parent mappings.
  Invalid model outputs remain scheduled failures in the denominator.
- **Secondary outcomes:** choice validity, oracle regret among the 12 measured
  configurations, prediction calibration, action/rationale, prompt/completion
  tokens, and model latency.

This is an exploratory, post-hoc follow-up because the training-size
interaction motivated it. Eight blocks provide a local pilot, not a
confirmatory power claim. The model cannot observe hidden-size measurements
through tools or files; only the experiment runner receives them after
decisions are recorded.

## Exploratory pilot 1 (weak-parent diagnosis)

The first 8-block run used `items1/threads64` as the fixed parent. It is
preserved at
`benchmark_results/cuda-feedback-presentation-final-20261203/`. The model
selected `items2/threads128` in all 8 pre-feedback decisions. Timing-only and
raw-NCU arms retained that same mapping in all 8 blocks; structured diagnosis
changed it in 3/8 blocks to `items4/threads64`, which was slower on both new
sizes. All strict artifact-level PFG events were zero. Timing-only/raw-NCU
choices averaged 21.8% regret against the best of the 12 tested mappings on
the new sizes; the structured arm averaged 59.1% regret. All 480 candidate
executions passed exact output checks.

The parent choice was weak: before any feedback, the prior-driven choice
already beat it by about 1.63× on the two hidden sizes. Thus this pilot cannot
show that feedback created the speedup. It does show that (a) the selected
prior action was not the hidden-size optimum, (b) the model did not improve
that action after timing or raw NCU, and (c) the structured card sometimes
induced a harmful action change. Several rationales repeated generic
parallelism claims instead of citing the presented measurements. This is a
useful negative/diagnostic result, not evidence that structured feedback is
generally harmful.

## Exploratory pilot 2 (strong-parent diagnosis)

The corrected run is preserved at
`benchmark_results/cuda-feedback-presentation-strong-parent-20261203/`.
It raises the fixed parent to `items1/threads128`, adds the
`items1/threads64` local control, and keeps `items2/threads64` as the probe.
The probe wins against its local control (about 1.66× at the search size) but
loses to the fixed parent (about 0.83×, using parent latency / probe latency).
The model made one shared precommit choice and one response per feedback arm
for each of eight blocks; the shared choice was `items2/threads64` in every
block.

Both fresh holdouts (1,070,221 and 1,302,097 elements) were evaluated over all
12 mappings with 20 randomized-order paired samples per mapping and size.
All 480 candidate executions passed exact output checks. On these holdouts,
`items1/threads128` had the lowest measured median on both sizes;
`items2/threads64` took about 20% longer. The strict decision-level PFG
counts were timing-only **1/8**, raw NCU **0/8**, and structured diagnosis
**2/8**. The paired structured-minus-timing PFG risk difference was 0.125
(exploratory 95% bootstrap interval 0 to 0.375); structured-minus-raw-NCU was
0.25 (0 to 0.625). These intervals are too wide for a treatment-effect claim.
No arm found a mapping more than 2% faster than the fixed parent. Mean oracle
regret was 18.2% for timing-only, 20.6% for raw NCU, and 15.7% for structured
diagnosis.

This pilot suggests a narrow mechanism worth testing: the structured card
occasionally helped the model abandon a locally attractive but globally weak
mapping and recover a mapping near the strong parent, while raw counters alone
did not. It does **not** establish that structured diagnosis is superior:
there were only eight blocks, one model/device, and one task. The observed
PFGs are recoveries to near-parent quality, not newly discovered
faster-than-parent mappings. Several responses in all arms incorrectly called
the probe faster than the fixed parent. The numeric field
`probe_over_decision_parent_speedup` uses parent/probe latency, so values below
1 mean the probe is slower; the name and direction were too easy to misread.
The next runner revision should use explicit `parent_latency_over_probe_latency`
and `probe_latency_over_parent_latency` labels, validate cited claims against
the evidence, and require a prediction of how the selected action should change.

The arms had the same number of model calls and completion-token cap, but not
the same input-token cost: mean prompt sizes were about 932 (timing), 1,325
(raw NCU), and 1,449 (structured). Thus this was not a total-token-matched
comparison. The result is exploratory and post hoc; do not pool its PFG with
Pilot 1, whose parent and estimand differed.

## Readback calibration (2026-12-03)

Before asking the model to choose another mapping, remove the choice entirely:
can it state two observed directions without swapping references? The
[`readback runner`](../scripts/run_cuda_feedback_readback.py) uses one archived
CUDA timing fixture and 11 synthetic controls. In each of six fixture pairs,
reflecting both reference latencies around the unchanged probe reverses the
correct answers. The same `qwen2.5-coder:7b` receives each case in both formats,
with a shared seed, randomized format order, and the same completion cap.
Malformed and incomplete responses count as failures. The gate, saved before
calls, requires at least 11/12 cases with both answers correct, 5/6 complete
reversal pairs, and a correct answer on the archived measurement.

| Calibration | Format | Both correct | Reversal pairs | Measured case | Mean input tokens |
|---|---|---:|---:|---|---:|
| Initial | Legacy speedup names, with a definition | 8/12 | 2/6 | Fail | 149.4 |
| Initial | Explicit probe/reference latency ratios and direction legend | 6/12 | 0/6 | Fail | 159.5 |
| Follow-up | Explicit ratios, same as initial | 6/12 | 1/6 | Fail | 162.7 |
| Follow-up | Explicit ratios plus program-computed directions | 12/12 | 6/6 | Pass | 199.7 |

The follow-up retains the measured case and its reversal but draws five new
synthetic fixture pairs. The numeric-only prompts repeatedly elicited the
opposite of both actual directions on the measured case. Adding the
program-computed directions changes this into a readback check: passing shows
the comparisons can be transmitted in this format, not that the model inferred
them from counters or selected a better mapping. Neither calibration measures
PFG or executes new CUDA benchmarks. Input tokens were **recorded, not
matched**, so this is not an input-length-controlled format-effect estimate.

Artifacts: `benchmark_results/cuda-feedback-readback-20261203/` and
`benchmark_results/cuda-feedback-readback-computed-20261203/`; each preserves
the frozen protocol, full request/response records, and machine-scored results.

## Token-matched decision replay (2026-12-03)

The [decision runner](../scripts/run_cuda_feedback_decision.py) reuses the
archived CUDA binary, search-size timing, and NCU receipts. For each of 12
blocks it randomizes the mapping menu labels, obtains one shared precommit,
and makes one more call for each of four arms in randomized order. All three
feedback arms get the same machine-computed comparisons, timing, and
reference identities. Raw NCU adds counters; diagnosis adds a scoped
interpretation to the same counters. The no-feedback arm gets another call
but no measurements. Retain-parent always deploys `items1/threads128` without
calling the model. The task asks what to deploy, not what to try next.

The protocol locked a maximum spread of four observed prompt tokens per
block before preflight. Seven one-token preflight calls fixed the padding;
all 48 postcommit calls actually used 688 input tokens and the same
96-token completion cap. Padding equalizes input length, not the attention
effect of filler versus evidence. There were 60 decision calls in total,
including shared precommits. No arm receives a failed candidate's score from
the holdout. Readback is scored separately from the mapping and no block is
removed if it is incorrect.

After freezing choices, both new sizes (1,486,537 and 731,531) were
benchmarked across all 12 configurations in 20 randomized paired rounds;
all 480 executions passed exact output checks. PFG requires a paired
bootstrap lower bound above 1.02× relative to precommit and a point estimate
within 2% of the fixed parent at each size. A separate parent win requires a
paired bootstrap lower bound above 1.02× at *both* sizes relative to the
parent. Oracle regret here is excess median latency relative to the best
measured configuration at each size, averaged across sizes and valid choices.

| Arm | Correct readback | PFG | Beats parent | Mean oracle regret |
|---|---:|---:|---:|---:|
| No-feedback retry | 0/12 (should report unknown twice) | 0/12 | 0/12 | 81.34% |
| Timing | 12/12 | 0/12 | 0/12 | 68.28% |
| Raw NCU | 12/12 | 0/12 | 0/12 | 55.31% |
| Diagnosis | 12/12 | 0/12 | 0/12 | 57.19% |
| Retain parent | — | 11/12 | 0/12 | 0.07% |

Every postcommit choice was valid. The no-feedback model reported `unknown`
for the parent but guessed a direction for the local comparison in all 12
retries. The measured-feedback arms read both directions correctly on all 36
calls yet never selected the parent or the near-tied `items1/threads256`.
Counters changed choices and mean regret relative to the no-feedback retry,
but there was no threshold-level recovery in any model arm. The 11/12 PFG
for the zero-call baseline demonstrates why recovery from precommit cannot
itself be credited as new optimization. This is one GPU, one model, one
workload, and one holdout surface shared by all 12 blocks. The parent was
within 0.14% of the best measured median at each size, so this is primarily a
test of falling back under conflicting evidence, not a positive control for
discovering a better mapping.

The next design should distinguish a **deployment choice** (which can safely
retain the parent) from an **exploration choice** (which spends a measurement
budget to learn about an unmeasured configuration). Use a deterministic
retain-if-not-beaten policy as well as model retries, and add independent
task/device cells with verified headroom above the parent. A good readback
or improved ranking should not be enough to deploy a candidate.

Artifacts: `benchmark_results/cuda-feedback-decision-matched-20261203/`.
The frozen calls, timing pairs, protocol, token preflight, and paired
decision outcomes are retained separately.

The [one-probe search and deployment replay](CUDA_PROBE_DEPLOY_EXPERIMENT.md)
implements this split and adds the independently calibrated transpose cell.

## Claim boundary

This measures feedback-conditioned **configuration selection** for one
synthetic elementwise kernel on one RTX 5060 Ti and one local model. The tested
binary performs exact output validation for each run, but this is not a
general source-level proof. A lower regret or a higher PFG in this pilot does
not establish transfer to GEMM, other devices, other models, or free-form CUDA
code generation.

Do not attribute a result to “occupancy” based only on NCU correlation. Do not
merge synthetic red-team inputs, empirically executed failures, hardware
selection quality, and LLM feedback gain into one success count.
