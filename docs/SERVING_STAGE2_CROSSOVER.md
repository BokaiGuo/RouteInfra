# Stage 2 crossover: fixed engine, matched symptom, distinct interventions

The calibration runner locks two input-length families and crosses each with
both workload states and all three actions. Both states share the exact resume
input for each paired trial. A changes resume priority; B changes GPU KV slots.
The idle/non-target aspects of the request history intentionally differ between
A and B. SGLang, BF16, FlashInfer and HiCache are otherwise fixed. Each action
runs on a fresh process in a cyclically balanced order. The calibration gate
is the same for both families: 6 ms maximum sorted baseline gap, positive
full-workflow return above 4.834657 ms for the right action in all three
repetitions, and nonpositive return for the wrong action. The runner measures
steady execution only; it does not claim pool resizing is hot or free.

Queue stats plus a dedicated Nsight Systems replay constitute mechanism
evidence. Do not use profiled timings for the full-workflow estimate. H→D
summed CUDA copy durations can overlap; they are not the full critical-path
KV stall. Admission requires both active decode clients plus a waiting
contender and the expected first-token order. Queue logs alone cannot certify
that scenario.

```sh
PYTHONPATH=. python scripts/run_sglang_stage2_crossover.py \
  --model <local-model-snapshot> --out-dir <fresh-calibration-directory>
PYTHONPATH=. python scripts/run_sglang_stage2_crossover.py \
  --model <local-model-snapshot> --split holdout \
  --calibration <calibration-directory>/summary.json --out-dir <fresh-holdout-directory>
```

The second command refuses to start without passing calibration under the
same model and gates. Once launched, every declared family and missing cell
is represented in the audit. No eligible subset is chosen from holdout.

C is a separate causal assay: `run_sglang_stage2_cliff.py` compares quiet,
burst, intermediate drain, and temporary ingress cap, then counts completion
and effective prefix reuse under common arrivals with the intervention
removed. Reuse is derived from the engine's cached-token report; this is not
a device-tier hit metric. The program preserves failed branches and does
not label transient behavior as a cliff. D can be audited with
`audit_sglang_stage2_short_window.py` using measured cutover costs and
counterbalanced steady-state confirmation. A large cutover cost alone is
insufficient; the legal action must first have a repeatable gross benefit.

`serving_stage2_study.run_case` compares `prior`, the same-parent reveal
pair and operational policies. It refuses to evaluate an ineligible holdout
case. Round 0 is a separate, charged call; post-feedback gain compares the
two matched arms, not the winner versus the original default. The optional
HTTP planner uses `.[research-serving]`. It records provider usage for
checking input-token parity; it does not claim automatic tokenizer matching.
Any mismatched pairs remain in the unconditional audit and cannot support an
equal-token claim. For DAG ablations use `dag_inputs` to supply the same
pre-declared facts in text and numeric form; choose baseline encoder fields
and fit rows on calibration only. Structured and metrics-only baseline
variants are reported separately. Joining and validating these data does not
constitute a live LLM evaluation.

## Real calibration run

`benchmark_results/sglang-stage2-cross-cal-v1`: 18 fresh SGLang process
launches, 72 complete cells (36 unprofiled and 36 profiled). There were no
process failures. Neither family qualified. Baseline gaps were 11.54–15.73
ms and 16.51–17.06 ms, beyond the 6 ms gate. In the profiled trials, A's
queue dropped from 22.95–23.67 ms to 0.18–0.21 ms, but its required
admission predicate did not pass. B had 190 or 218 MiB of large H→D
copies before the KV action and zero after it. Unprofiled median savings on
B were 10.03 and 3.55 ms; median full-workflow savings for A's schedule
action were 0.07 and 0.21 ms. These are steady replay point estimates, not
deployment return. Held-out A/B testing and planner calls did not start.

`benchmark_results/sglang-stage2-cliff-v1`: both length families completed
all four intervention branches without errors and passed the trace
comparability and observed-token checks. Neither showed persistent
post-burst degradation after the common frontier, so neither qualified as
a cache cliff. The admission branch's recovery predicate alone is not
evidence of a treatment effect when the untreated branch also recovers.

Re-auditing the earlier D receipts at 16 workflows also failed eligibility:
even the optimistic gross estimate was less than 138 ms against a measured
minimum eligible cutover of 15.168 s, but the gross benefit did not exceed
the frozen steady-state noise floor.

## Independent parent reconstruction

`run_sglang_parent_reconstruction.py` compares two independent same-config
`keep` processes and a larger KV pool on new lengths 1472 and 1824. It repeats
that design with Nsight Systems for diagnostics, keeping profiled timings out
of the primary workflow comparison. The same-config test requires matching
cache signatures and H→D bytes, covered kernel windows, a valid admission
witness for A, token parity, and keep/keep workflow differences no larger than
4.834657 ms. These are behavioral checks, not a snapshot of the GPU cache or
an internal scheduler-state attestation. Each process runs three repeats;
the repeats are not independent process launches.

The local run `benchmark_results/sglang-parent-reconstruction-v1` completed
six processes and 72 replayed workflows without process errors. Neither A
family reproduced the required admission witness. For B, the two keep
processes repeated exactly 182 MiB and 226 MiB of measured H→D copies
respectively for the two lengths, and the large pool removed those copies in
every profiled repeat. Nevertheless, keep/keep workflow gaps reached 23.52
and 9.09 ms respectively, while median steady workflow gains against the
faster keep repeat were 2.99 and 4.56 ms. Neither family passed. The pool
transition was not measured, and no planner was called.

Next, anchor A on an observable engine admission boundary rather than a
fixed client sleep. For B, fix pool sizes and vary the number of independently
witnessed restore events per complete workflow on new families, using
process-blocked same-config repeats to check the measurement floor before
testing feedback. Do not reinterpret repeated transfer bytes as a repeated
end-to-end gain.

## Event-gated admission and eight-resume dose

`run_sglang_event_and_dose.py --track a` listens to the local scheduler's
decode-step log for two running requests and one queued request before
submitting the continuation. It verifies the streamed ordering afterward.
In `sglang-event-queue-v1` all six pairs reconstructed the intended queue
and flipped the admission outcome with priority. This was a single-process
mechanism test with detailed logging, not an independent-process attestation.
Queue reductions were 23.87–30.84 ms, but resume TTFT was 259.96–308.05 ms
against the unchanged 100 ms target. One pair failed token parity and the
whole-workflow gains were inconsistent.

`--track b` uses two new lengths (1600 and 1712). Within each pool size the
zero- and eight-dose traces have the same request multiset; only the order of
each target prime and its two pressure requests changes. Profiled replays
witnessed zero versus eight H→D-bearing resume windows in the 4096-slot
pool for both lengths, and zero in the 8192-slot pool. Separately, the plain
4096/8192/8192/4096 process sequence measures the interaction of pressure
and pool size on whole-workflow wall time. Both paired-order median effects
must beat the maximum observed absolute same-pool interaction, or the
existing 4.834657 ms floor if larger. Cutover and planner costs are not
measured in this experiment.

In `sglang-eight-dose-v1`, the 48 plain workflow replays met the frozen
SLO and token-parity checks. At length 1600 the paired-order median
interactions were 36.55 and 13.22 ms against a 29.71 ms floor. At length
1712 they were 45.39 and 17.40 ms against a 35.69 ms floor. Both families
failed: the reverse-order effect was positive but within the observed
same-config variation. No linear dose-response claim follows from the
two dose levels. A follow-up should balance dose order within each
process and replicate process blocks to separate process/order variation
from the intervention before spending planner calls.

### Fixed tool release and new-family validation

`run_sglang_event_and_dose.py --replicate --holdout` keeps the 26-step
queue trigger for A but defines tool release independently, 160 ms after
the two-decoder start barrier. The target cannot be submitted before that
release. In `sglang-fixed-tool-v1` both arms reconstructed the queue in
all six pairs; the default arm took 116.42–121.83 ms from release to first
token and the high-priority arm took 94.03–94.64 ms. One pair failed
full-cohort output parity. The priority effect on user-visible recovery
does not imply a repeatable gain in workflow completion, and the A pair
is not eligible for a planner experiment under the unchanged gates.

For B, the same command with `--track b` freezes the previous balanced
block protocol on lengths 1552 and 1792. The report separates the
eight-dose absolute pool savings from the zero-dose-adjusted interaction.
Only the absolute savings could be used in a pool payback calculation;
the interaction is a mechanism estimand, not a budget credit.
The separate `run_sglang_cutover_cost.py` rerun measures an actual
single-replica 4096→8192 replacement, from closure to drain, shutdown,
restart and matching canary. It does not measure live migration.

The first B profile attempt had incomplete kernel coverage and did not
enter scoring. A fresh attempt with a 60 s capture window confirmed the
eight-to-zero copy-window change for both families, then completed 128
unprofiled workflows. Both passed token parity and the SLO checks, but
neither passed the process-noise gate. The weakest interaction estimates
were 12.13 and 20.75 ms, against 72.30 and 77.81 ms floors respectively.
The 1552 family even had a negative high-dose absolute saving in one
process pair. The three independent cutovers took 14.96, 21.47 and
21.09 s; all matched canary tokens, but two failed steady-state SLO.
There is no validated deployment payback estimate for these new families.
No planner was called.

### Late queue trigger and balanced process replication

`run_sglang_event_and_dose.py --track a --replicate` moves the trigger to the
26th consecutive qualifying decode step at new lengths 1648 and 1744. In
`sglang-late-queue-v1`, all six pairs reproduced the competition and changed
the winner, and all 12 continuation requests met the 100 ms limit
(52.63–81.93 ms). One pair at length 1744 differed in the longer background
decoder's output, so the full-cohort parity gate failed. Whole-workflow
median gains were 0.39 ms at length 1648 and −0.21 ms at length 1744. This
demonstrates a controllable, SLO-compatible queue intervention, not a
validated end-to-end action. The 100 ms check starts at continuation
submission; waiting for the later trigger is not in that TTFT, but is
included in whole-workflow time. This is not evidence of faster recovery
from an unchanged tool-completion timestamp.

`--track b --replicate` keeps the prior 1600/1712 families for a direct
replication. Each of eight unprofiled processes runs four paired dose trials
per family, with each dose preceding the other twice. The second independent
block reverses the starting capacity. The gate compares each block's
order-specific difference of process medians to the largest gap between
same-capacity process medians (with the existing 4.834657 ms minimum).
Request-level timings are not counted as independent process repeats.

`sglang-eight-dose-blocks-v1` completed 128 unprofiled workflows; both
families passed token parity and the frozen latency bounds. Independent
profiles again witnessed all eight expected copy windows at 4096 slots and
none at 8192. At length 1712, the four block-by-order interaction estimates
were 15.31, 14.88, 13.35 and 16.39 ms, all above the 4.83 ms floor. At
length 1600, they were 11.69, 10.43, 20.37 and 12.38 ms against a 12.38 ms
floor; the family did not pass. These are within-family replications, not
new-family generalization or net deployment savings. The estimand subtracts
the zero-dose workflow contrast from the eight-dose contrast because
reordering the phases also changes how much of the tool-wait window overlaps
with work. No model calls or cutover were included.

### Phase timing audit and unprofiled recheck

`scripts/audit_sglang_phase_noise.py` partitions the original workflow wall
clock into target prime, two pressure requests, resume request, uncovered
tool wait, and remaining client gap. Tool wait overlapped by requests is
not charged a second time. Within each process the script pairs doses by
trial and takes the middle full contrast vector(s) ordered by whole
workflow time, so the parts add to the original median. The original
whole-workflow gate is unchanged.

In the `sglang-eight-dose-holdout-v2` archive, the largest same-pool
contrasts at lengths 1552 and 1792 were −72.30 and −77.81 ms.
Resume contributed −66.80 and −73.49 ms respectively; pressure contributed
−39.30 and −43.71 ms, partially offset by prime (+34.65 and +40.07 ms).
The uncovered tool-wait component did not move in either contrast.
Client-observed resume time includes more than H→D work and cannot
identify the cause of the drift.

The independent, unprofiled `sglang-b-wall-recheck-v1` ABBA block reran
the same two lengths, with two trials per dose pair in each process:
32 scored workflows and 1,024 generation requests, excluding warmup.
Token digests matched across paired conditions and all workflows passed
the existing latency bounds. The largest same-pool contrasts were
16.72 and 12.66 ms in magnitude. The 1552 contrast included 8.56 ms
of pressure and 6.75 ms of resume; the 1792 contrast included 6.11 ms
outside resume in net magnitude with no tool-wait movement. Even the
8192-slot negative controls varied by 12.54 and 11.01 ms, despite no
resume readback in the earlier independent profiles of that capacity.
The cross-pool interactions were +23.44/+19.27 ms and +13.08/+36.75 ms.
The recheck does not reproduce the original drift magnitude, does not
replace the prior holdout floor, and is not new-family confirmation.

For A, the six valid fixed-tool pairs in `sglang-fixed-tool-v1` had one
digest mismatch: the 52-token-budget background decoder, at target
length 1808 in trial 0. The prime, continuation, contender, and shorter
background request matched. The archive identifies the changed request,
not the first differing token or why it changed.

Next isolate B with a no-readback negative control that perturbs only
pressure-request timing across independent process blocks, and compare
submission, first token and completion in separate diagnostic runs.
For A, repeat the same priority on the same input alongside the
cross-priority pair and record the first differing output index. No
planning model was called and no cutover cost was collected in this round.

### Pressure-timing intervention and token-level parity

`scripts/run_sglang_phase_interventions.py` ran both controls in
`sglang-phase-interventions-v1`. For B, the two pressure requests kept
their inputs and order. Only the start of the pressure sequence moved
by 25 ms after the prime; the resume deadline stayed fixed at 450 ms
after prime completion in both arms. An independent Nsight Systems run
found CUDA kernel activity and zero H→D bytes in all 16 profiled resume
windows. The scored measurements did not use a profiler.

Across two independent processes, two lengths and two paired trials
per process and length, all eight B pairs matched output digests. The
first pressure request moved 25.01–25.06 ms at submission but only
18.66–19.90 ms at first token and 18.65–19.90 ms at completion. The
median paired change in resume-submission timing was within ±0.05 ms;
resume-first-token changes ranged from −0.25 to +0.18 ms. Whole-workflow
paired changes ranged from −8.03 to +5.01 ms. These are ranges over
trial pairs, not confidence intervals or independent per-request
replicates. Here the fixed idle window absorbed the pressure shift;
the result does not rule out spillover when pressure and resume are
closer or overlap. This is a negative control, not evidence of a
profitable KV action or a reason to relax the existing gate.

For A, each of six fixed-input groups ran priorities 0 and 10 twice
in ABBA or BAAB order. All 12 same-priority comparisons matched. The
priority switch flipped the target/contender order in all 24
cross-priority comparisons, but all four comparisons of the previously
suspect input (length 1808, trial 0) diverged at output index 42
(zero-based) in the longer background request. Those four comparisons
reuse the same four runs; they constitute one affected input, not
four independent failures. Priority 10 reached the first token in
92.25–93.83 ms after tool completion versus 114.83–120.29 ms for
priority 0. The action still fails the full-output parity gate; no
claim about the underlying numerical mechanism follows from token IDs.

### Pressure frontier and decode batch witness

`sglang-pressure-frontier-v1` fixed the resume deadline at 300 ms after
prime completion and moved only the second pressure submit to −150,
−40, or +40 ms relative to that deadline. Independent profiling observed
GPU kernels but no qualifying H→D copy (at least 4 KiB, completed within
the window) in 18 resume windows. In two unprofiled processes, the
−40 ms arm overlapped pressure at resume submission in all 24 rounds;
its eight trial-pair median increases in resume latency were
62.54–74.99 ms relative to −150 ms. The +40 ms arm changed resume
latency by −0.45 to +0.45 ms but increased whole-workflow wall time
by 361.69–408.71 ms, because each round also waited for that late
pressure request. All paired request digests matched. This demonstrates
interference without observed KV readback at these points, not a
portable threshold or an approved serving action.

`sglang-decode-witness-v2` traced the scheduler subprocess's result
batch around the known A divergence. In every valid replay of the
affected input, the long background request was the only member for
tokens 39 through 43. Token 43 was 7436 at priority 0 and 220 at
priority 10, both with the original 52-token limit and with the run
stopped at token 43. The batch witness agreed with the client stream.
This rules out a different immediate batch membership as the
explanation; the short replay preserved the earlier concurrent schedule
and does not isolate earlier batch or KV history. No planning model
was called.

### Common-replay screen for symptom-matched actions

`sglang-matched-action-screen-v1` puts both mechanisms in the same
SGLang/BF16/FlashInfer replay. Advance the second pressure request
from −90 to −150 ms at 8192 slots, or compare 4096 to 8192 slots at
−150 ms, when pressure completes before resume. The −40 ms arm is
an additional near-boundary control. The screen requires token
parity, the original 100 ms resume / 3000 ms workflow bounds, no
more than 5 ms additional background TTFT, and whole-workflow
gains above the same-pool observed floor in both process orders.
The symptom match requires the observed resume P95s to agree within
5% in both comparisons. With three resume events per workflow this
nearest-rank P95 is the maximum, not a population-tail estimate.

Independent profiling covered all 36 resume windows. At 4096 slots
the observed transfers were 192 or 222 MiB per window, by length;
at 8192 slots there were no qualifying H→D copies. The unprofiled
ABBA run scored 24 three-round workflows (288 generation requests)
and all compared request token digests matched.

| Length | Pressure advance −90 → −150 (ms) | Larger pool at −150 (ms) | Same-pool floor (ms) |
|---|---:|---:|---:|
| 1552 | +35.57 / +33.39 | +13.57 / +2.34 | 6.67 |
| 1792 | +66.73 / +69.03 | +14.15 / +9.30 | 24.94 |

Pressure advance passed the screen at both lengths. At −40 ms the
1792 parent violated the fixed resume limit (100.33 ms) in one
process. The larger pool removed observed transfers but did not
reproducibly improve workflow wall time above the screen floor.
Neither offset gave a qualifying symptom match. At −90 ms pressure
P95 was 27.91–28.15 ms (1552) or 38.09–39.09 ms (1792), versus
16.91–26.19 or 17.60–24.91 ms for the small-pool-only symptom.

This screen does not establish an orthogonal action menu or any
net deployment benefit: pool changes were compared across independent
static processes, with no live cutover cost measured. Before tuning
the symptom match, test whether a longer fixed-deadline workflow with
more verified readback opportunities can yield a repeatable KV
benefit relative to a predeclared within-pool control. Hold out
new families for confirmation. No planner was called.

### Fixed-deadline readback dose

`sglang-fixed-deadline-dose-v1` repeats the same nonoverlapping pressure
schedule in a nine-round workflow. Both capacities use the same
300 ms prime-to-resume deadline and −150 ms second pressure offset.
The end of round three is a nested checkpoint, not an independent
sample. The primary contrast is the small-minus-large elapsed time
for rounds four through nine, with the corresponding same-capacity
process differences as a negative control. This subtracts the
shared work of extending the workflow; it does not randomize an
isolated transfer within one running engine. The whole nine-round
effect must also pass in both process orders, and token parity,
nonoverlap, and latency bounds still apply.

Independent profiles observed nine readbacks per length at 4096
slots (192 MiB per resume at 1552 tokens and 222 MiB at 1792), and
no qualifying H→D copies in the 18 corresponding windows at 8192
slots. Four unprofiled processes in ABBA order completed 16 scored
workflows (576 generations excluding warmup). Token digests matched,
pressure completed before resume, and the resume and workflow limits
held.

| Length | Full workflow gains (ms) | Extra six rounds' gains (ms) | Same-pool floor for extra rounds (ms) |
|---|---:|---:|---:|
| 1552 | −64.49 / +34.30 | −45.68 / +29.13 | 84.51 |
| 1792 | −124.73 / +61.16 | −77.89 / +33.69 | 81.43 |

Positive values favor the larger pool. Neither length passed:
both whole-workflow and suffix effects changed sign across the two
process comparisons. Both exceeded the allowed 5 ms background TTFT
penalty on at least one request. More observed copies therefore did
not give a repeatable workflow gain in this design. The negative
control also grew with the workflow; the result is inconclusive about
the incremental cost of a readback, not evidence of zero cost.

Before increasing the dose again, test whether residency can be
varied within one running engine under an unchanged arrival schedule.
Use separate profiles to label hit/readback, interleave scored pairs
without a profiler, and retain same-residency pairs as a noise control.
Do not proceed to symptom matching or a planning-model comparison on
the present KV action. No live pool cutover was measured.

### Within-process residency pairs

`sglang-residency-pair-v1` fixes the 4096-slot pool, request multiset,
and round-relative arrival slots (0/140/280/450 ms). Permuting which
prefix occupies each of the first three slots prepares GPU-resident or
host-backed target KV. Each unprofiled process runs both conditions in
ABBA and BAAB blocks. This controls process differences and balances
measurement order; it does not isolate the copy from all effects of
changing the priming order.

An independent profiler run covered 12 resume windows. All six
host-backed resumes showed H→D copies (192 or 222 MiB, by length);
none of the six GPU-resident windows showed qualifying copies. Both
conditions reported prefix cache hits. In 32 scored workflows
(384 generations), paired output digests matched, the final pressure
request completed before resume, arrival jitter stayed below 0.45 ms,
and the frozen resume and workflow latency bounds held.

| Tokens | Whole-workflow savings for GPU residency (ms) | Same-residency floor (ms) | Pairs above floor |
|---|---:|---:|---:|
| 1552 | 9.18–27.96 | 15.95 | 3/8 |
| 1792 | 10.88–36.63 | 14.87 | 7/8 |

All 16 observed contrasts favored GPU residency, with block median
resume differences of 3.76–8.49 ms. Neither family passed the
predeclared requirement that every paired gain exceed the observed
same-state floor. The pairs share process blocks; they are not 16
independent replications. A prospective study should freeze a
block-level estimator on fresh inputs and manipulate residency before
the scored window without permuting the scored workload, explicitly
charging any preparation required by a deployment action. This run
did not test live cutover, symptom matching, or a planning model.

### Prepared residency, identical scored continuation

`sglang-prepared-residency-v1` fixes the 4096-slot pool, model,
attention backend, and scored prompt within each quartet. After a
cache flush, three unscored requests at 0/140/280 ms prepare the
target's residency. The scored window begins at the common 450 ms
release and includes the resume and its dependent hot follow-up.
Preparation still permutes the first three requests, so this
estimates the effect of the prepared state on the continuation;
it is not an isolated DMA latency estimate.

The profiler witness ran separately: all four host-backed resumes
showed qualifying H→D copies (200 MiB at 1616 tokens, 228 MiB at
1840); no copy of at least 4 KiB was attributed to any of the four
GPU-resident resumes or eight hot follow-ups. All 16 windows had
CUDA kernel activity and reported prefix hits.

The unprofiled pass used three independent processes, each with
ABBA and BAAB quartets at each length. The frozen family gate
required every process's mean paired gain to exceed the higher of
5 ms and the largest process mean absolute same-state difference.
The unit of replication is the engine process, not the individual
request. Positive gain means GPU residency was faster.

| Prompt tokens | Process mean gains (ms) | Same-state/practical floor (ms) | Gate |
|---|---:|---:|---|
| 1616 | 12.28 / 6.34 / 12.11 | 5.31 | pass |
| 1840 | 7.67 / 3.47 / 7.01 | 5.00 | fail |

The six process-level hot-follow-up contrasts ranged from −0.96 to
+0.93 ms, while first-token contrasts were positive in all six
blocks. The larger transfer did not yield a reliably larger gain.
All 48 scored continuations (96 scored generations, plus 144
preparation generations) passed within-quartet token parity, prefix
hit, and latency gates. Worst resume first-token latency was
47.78 ms; worst scored continuation was 66.40 ms; workload
submission jitter was below 0.43 ms.

Mean reset-to-release wall time was 453.16 ms for GPU preparation
and 452.96 ms for host preparation, including the fixed pacing
window. The summed request wall time within that window was
333.90 ms and 333.75 ms respectively; these are not additive
charges. This measures a controlled state preparation, not a live
switch or the cost of sustaining residency under production pressure.

Reproduce with `PYTHONPATH=. python scripts/run_sglang_prepared_residency.py
--model <local-checkpoint> --out-dir <new-output-dir>`. The runner
writes the frozen protocol before launching the engine, keeps the
profile and unprofiled receipts separate, and scores every planned
quartet. Do not use the passing family as a general deployment
label: the second was retained and failed. Next, freeze a dose
contrast on fresh families that changes the number of independently
verified readbacks without changing the scored continuation between
arms; separately bill the actual intervention and track GPU
residency cost before symptom matching or planner comparison.

### Prepared KV readback dose and proactive warm-up

`sglang-prepared-kv-dose-v1` measures a two-request continuation
after four unscored preparatory requests. It uses new 1632- and
1888-token input families, the same model, BF16 FlashInfer, and
the same 4096-slot GPU KV pool. Preparation permutes the same
four requests to target 0, 1, or 2 reads. The scored path always
starts at 820 ms, runs the same two prompts in the same order
within each block, and releases the second after the first
completes. The 1-read arm targets the second position only.
The experiment concerns this prepared-state intervention, not a
claim that cache and kernel state are otherwise identical.

A fourth arm starts in the same state as the 2-read arm and sends
two real warm-up requests at 660 ms, before the common release.
This is a request-based warm-up, not a native asynchronous KV
prefetch. It uses the same GPU KV allocation. Charge its full
measured request-span wall time to the intervention and report
that accounting separately from foreground latency. Fixed idle
lead time is common to both arms and is not charged a second time.
This accounting is not a measurement of the opportunity cost on a
busy shared GPU or of a live pool cutover.

The profiler runs separately and must witness the readbacks at
the expected positions, including both warm-up reads and neither
scored request in the warm-up arm. The unprofiled pass uses three
independent engines, two counterbalanced blocks per family per
engine, and same-arm repeats as a noise control. Each contrast
passes only if every valid process mean exceeds the larger of
5 ms and the largest process mean absolute same-arm difference.
The 2–0 endpoint and both adjacent increments are separate gates.

Run `PYTHONPATH=. python scripts/run_sglang_prepared_kv_dose.py
--model <local-checkpoint> --out-dir <new-output-dir>` to capture
the frozen protocol, profiler witness, and raw/aggregated receipts.

The independent profiler covered 20 request windows with kernel
activity and prefix hits. All ten intended reads moved 202 MiB
(1632) or 234 MiB (1888) per request. The other ten windows had
no qualifying H→D copy (minimum copy size 4 KiB). All three
plain-process logs reported 0.25 GB each for GPU K and V pool
allocation; that is reserved pool size, not per-arm peak VRAM.

| Prompt tokens | 2–0 process means (ms) | Noise/practical floor (ms) | Two-read effect | Both increments |
|---|---:|---:|---|---|
| 1632 | 9.43 / 15.68 / 13.40 | 5.00 | pass | fail |
| 1888 | 16.64 / 16.45 / 17.60 | 10.54 | pass | fail |

At 1888 tokens one process had a negative 2–1 contrast (−2.59 ms).
The endpoint confirms a continuation cost for two reads under
this setup, not a stable marginal cost per read. In the warm-up
arm the foreground saved 12.16–19.70 ms across process/family
means, but warm-up consumed 53.39–61.67 ms. Under the frozen
accounting the net was negative in all six cells (−47.76 to
−39.60 ms). The warm-up moved the reads rather than avoiding
their work. Background overlap or a different prefetch path can
change the economics and was not tested.

All 96 plain continuations (192 scored generations, 384
preparation generations and 48 additional warm-up generations)
passed token, cache-hit and latency gates. The maximum scored
continuation and first-token latencies were 92.90 ms and 46.93 ms.
There was no planning-model run or live cutover. Next, evaluate an
action that prevents eviction instead of replaying reads ahead of
time. Bill the KV capacity it holds by measuring the impact on
competing sessions, and use a fixed pressure schedule with a
same-policy noise control before advancing to symptom matching.

### Retention externality at fixed capacity

This is a single-GPU SGLang/HiCache mechanism experiment with a
4096-slot pool, BF16, FlashInfer, and two synthetic input lengths
(1680 and 1872). The experimental scheduler hook lowers the
target branch's priority **for GPU eviction only**; it does not
pin non-evictable memory or change host eviction. The two arms
otherwise use the same scheduler and send identical prompts at
the same scheduled offsets within each scenario. The protected
target is selected through a local file in this lab harness; this
is not a production configuration surface.

After priming target and competitor, the workload issues a cold
pressure request. A request then either reuses the pressure
prefix (`victim_idle`), or returns to the original competitor
prefix (`victim_returns`), before returning to the target. The
score sums release-to-completion times of pressure, peer, and
target, charging the full measured selector update to retention.
Competitor and pressure TTFT tails are measured per role as the
sample maximum, not as a serving p99. The promotion screen
requires no additional profiled competitor KV bytes, a mean
target saving above 5 ms in every process, net saving above
the larger of 5 ms and the maximum process mean absolute
same-arm difference, and no background tail degradation above
5 ms. Token and 100 ms TTFT gates are additional requirements.

The first trace-design attempt (`v1`) used full-length pressure
and evicted both prefixes: the local engine requests eviction
of the allocation size rather than only the shortfall. `v2`
reduced pressure to 1152 tokens, enough to force eviction but
shorter than one original prefix. It showed the desired idle
victim contrast, but failed the original mechanism hypothesis
when the victim returned: its reload caused a second target
readback even with retention. Neither attempt launched the
unprofiled stage. `v3` kept the `v2` requests and thresholds and
froze this alternative as a **separate reproduction of a
calibration observation**. The promotion criteria did not
change. Small cold-input transfers are not counted as KV
readback (1 MiB per-window threshold; all copy bytes retained in
the receipts).

Reproduce with `PYTHONPATH=. python scripts/run_sglang_retention_externality.py
--model <local-checkpoint> --out-dir <new-output-dir>`.

The independent `v3` profiler covered all 24 scored request
windows. With an idle victim, retention removed the single
target readback and added no competing readback. With a
returning victim, the target still read back, and its peer
added 208 MiB (1680) or 232 MiB (1872) of H→D in the profiled
window. This is a readback cascade, not just a swap in who
pays for one read.

| Prompt tokens | Victim behavior | Net process means (ms) | Net floor (ms) | Promotion |
|---|---|---:|---:|---|
| 1680 | idle | 8.11 / 1.51 / 3.06 | 5.80 | fail |
| 1872 | idle | 0.93 / 2.03 / 0.51 | 5.00 | fail |
| 1680 | returns first | −1.87 / −1.70 / −1.32 | 5.00 | fail |
| 1872 | returns first | −2.63 / −7.95 / −2.81 | 5.00 | fail |

In one 1872-token returning-victim process the peer sample
maximum TTFT rose from 17.83 ms to 40.03 ms. All 96 unprofiled
traces passed output parity and the absolute scored TTFT gate
(maximum 78.62 ms across 288 scored requests); this did not
imply noninferiority. The GPU pool allocation was unchanged
(0.25 GB each for K and V, as reported by the engine).
Selector update means were 0.14–0.17 ms; these are local lab
costs, not live cutover or a production configuration API.

Next test a deterministic abstention rule against always retain
and never retain: use only causally available continuation
signals and prioritize vetoing retention when a displaced
prefix is likely to return first. Confirm with fresh traces that
include uncertain or incorrect forecasts. Another all-LRU
equivalent rule can avoid the cascade without creating a useful
deployment choice; establish a replicable profitable state
before interpreting any planner comparison.

### Retention with wrong and missing continuation forecasts

`sglang-retention-forecast-v1` freezes a stress grid crossing two
actual outcomes (victim idle / victim returns first) with three
pre-decision signals (no earlier return / earlier return / unknown).
The conditional policy takes only the forecast as input and abstains
unless it says no earlier return. Both forecast errors and unknowns
stay in the denominator. This balanced synthetic grid does not
estimate real-world forecast prevalence or accuracy.

On the 1584- and 1904-token families, a separate profiler run first
compares always and never retain at both outcomes. Three subsequent
unprofiled engines each replay the full grid twice under always retain,
never retain, and conditional, using identical request inputs and
release offsets across the three policies in a cell. The paired cost
is the sum of scored request response times plus actual selector
configuration for retention and decision overhead for conditional;
the selector reset needed by the harness on abstention is not billed.
The reference noise is the mean absolute discrepancy when conditional
and a baseline independently execute the same action. The block-level
receipt records safety, correct-safe gains, and overall gains
separately. Cascade counts for unprofiled traces are inferred from
their policy and outcome, with the signature verified in the separate
profiled process; they are not per-request transfer counters.

The independent profile passed all 24 request windows. In both
families, always-retain avoided the target read when the victim
stayed idle, but added a peer read of 196 or 236 MiB when the
victim returned first, without removing the target read.

| Tokens | Correct-safe gain vs never (ms, per process) | Full grid vs never (ms) | Full grid vs always (ms) |
|---|---|---|---|
| 1584 | +1.72 / +0.65 / −0.60 | +0.42 / +0.00 / −0.29 | +0.11 / +0.25 / −0.08 |
| 1904 | +2.34 / +3.10 / +3.93 | −0.18 / +0.16 / −1.21 | +0.25 / +0.59 / −0.92 |

Neither family passed. No correct-safe process mean cleared the
frozen 5 ms floor. The conditional policy selected retention on
12 of 36 returning-victim traces, versus 36 for always and zero
for never. These counts apply to the balanced grid and reflect
the profiled mechanism signature, not per-scoring-request
measurements. Incorrect safe forecasts cost 1.10–3.53 ms versus
never retain across process means. All 216 unprofiled traces
(1080 generations, 648 scored) passed timing, token parity and
cache-hit validation; maximum scored TTFT was 70.73 ms.

The next discriminating test should change the payoff of a
retention action: hold the pool fixed and compare short vs
repeated independently witnessed avoided evictions under the
same scored request stream, first under known continuation
schedules. Only then stress noisy signals on the new action.
No planner or live cutover was run.

### One retention decision across a four-window horizon

`sglang-retention-horizon-v1` tests the payoff under a known
continuation schedule, not the accuracy of any predictor. It
uses fresh 1920- and 1952-token inputs and fixes the 4096-slot
pool. After priming a target, the trace repeats four windows:
two fresh pressure prefixes, a reuse of the second pressure
prefix, and target resume. Both arms issue the same requests
at the same offsets. Retention sets GPU eviction priority
once; there is no flush, refresh request, or policy change
between windows. Displaced pressure prefixes do not return
later in this deliberately favorable schedule.

A separate GPU profile verified the intended signature in all
64 scored windows. Each baseline target resume transferred
238 MiB (1920 tokens) or 242 MiB (1952 tokens) H→D; the
retention arm removed all four qualifying target readbacks
per trace, with no qualifying competing readback in either
arm. Cache-hit and kernel-activity checks distinguish these
windows from prompt recomputation or missing trace coverage.

The unprofiled test reports the first window as a nested
contrast and all four as the primary contrast. Both charge one
selector update and include the sum of release-to-completion
latencies of all scored requests; this is not makespan or GPU
utilization. The frozen qualification checks three independent
processes with ABBA/BAAB repeats, same-arm timing noise,
token parity, 100 ms scored TTFT, and a 5 ms margin on each
background role's sample maximum TTFT.

| Target tokens | First-window net gains (ms) | Four-window net gains (ms) | Four-window floor (ms) |
|---|---|---|---:|
| 1920 | 5.47 / 2.75 / 6.81 | 16.15 / 13.66 / 18.39 | 7.13 |
| 1952 | 3.05 / 3.32 / 2.57 | 13.87 / 14.60 / 14.36 | 6.26 |

All six four-window process means exceeded the noise floor,
and the largest background sample-max TTFT increase was
3.20 ms, below the 5 ms bound. Nevertheless, neither family
qualified: four cold `pressure_a` requests exceeded the
absolute 100 ms TTFT SLO (100.02–101.38 ms), two under each
policy. These traces stay in the audit. This is evidence of
accumulated savings, not of a deployable policy. All runs
reported the same pool allocation (0.25 GB each for K and V),
and the mean selector update was 0.085–0.100 ms across
process/family cells. The unprofiled run covered 48 traces and
768 scored requests (816 generations including priming).

Next freeze a workload with more headroom for the cold
pressure requests, keeping the 100 ms gate unchanged. Verify
that it still forces four target readbacks in the baseline
and none with retention before scoring a new input family.
The test is still conditional on known continuation order;
predictor and planner comparisons have not been run.

### Short-pressure follow-up: the unchanged SLO now passes

`scripts/run_sglang_retention_horizon_short_pressure.py` keeps the
four-cycle schedule, 4096-slot pool, selector update, process ordering,
and every scoring gate unchanged. It uses fresh 1968- and 2000-token
target families and reduces only the cold pressure prompt lengths:
1280/1248, 1216/1184, 1152/1120, and 1088/1056 tokens over the four
cycles. This leaves more TTFT headroom without weakening the 100 ms
SLO or removing any cycle.

The independent profiler gate passed before scoring: each family had
four target H→D readbacks in the host-retention arm and none in the
GPU-retention arm, with no qualifying peer readbacks. The four target
copies summed to 1,023,410,176 bytes (1968-token family) and
1,040,187,392 bytes (2000-token family). All 64 profiled windows had
coverage and passed the expected readback/cache-hit checks.

The unprofiled run then passed both families in all three independent
processes. Each process mean below is the four-window, all-scored-request
latency saving after the measured selector-update fee; the same-arm
noise floor is 5 ms in every family/process cell.

| Target tokens | Four-window net gain by process (ms) | Same-arm noise (ms) | Target-only gain (ms) | Max background TTFT increase (ms) |
|---:|---|---|---|---:|
| 1968 | 15.62 / 13.60 / 13.54 | 3.56 / 2.37 / 2.45 | 13.18 / 12.98 / 12.47 | 0.54 |
| 2000 | 15.54 / 12.48 / 11.23 | 1.24 / 2.24 / 4.56 | 14.26 / 13.67 / 12.92 | 3.96 |

All scored requests met the unchanged 100 ms TTFT gate; the largest
observed scored TTFT was 79.85 ms. The largest background-role sample
maximum increase was 3.96 ms, below the frozen 5 ms bound. Both target
families passed the per-process requirement that four-window net gain
and target-only gain exceed their respective 5 ms floors. Pool allocation
remained 4096 slots (reported 0.25 GB each for K and V) in all three
scoring processes. The run covered 48 traces and 768 scored requests
(816 generations including priming); 4 targeted tests passed.

This resolves the prior SLO feasibility failure for this fixed,
known-continuation trace. It does not establish forecast quality or LLM
feedback value: retention is selected using the known continuation
schedule, and no planner was called.

### Four-window retention under continuation-forecast errors

`scripts/run_sglang_retention_horizon_forecast.py` carries the same fresh
input lengths, short-pressure schedule, four cycles, and 4096-slot pool
into a balanced forecast audit. Actual outcomes are either an idle
displaced prefix (reuse pressure-B) or an early-returning prefix (reuse
pressure-A). Forecasts are `no_earlier_return`, `earlier_return`, and
`unknown`; the deterministic conditional policy retains only for the first
signal. `always` and `never` remain matched controls. The balanced grid is
an experimental stress design, not an estimate of deployment forecast
prevalence.

The first profiler attempt was calibration only and did not pass the
initially assumed signature: on returning-prefix traces, retaining the
target also caused one target readback in the first cycle. That run was not
scored. The signature was frozen to include this effect and independently
rechecked with new token IDs before scoring. In the independent profile,
idle traces had four target readbacks under `never` and none under
`always`. Returning-prefix traces had four target readbacks under
`never`; `always` incurred four peer readbacks and one target readback in
the first cycle. No other qualifying peer/target readbacks appeared.

The independent profile covered 128 request windows. Across both lengths,
idle/never and returning/never each transferred 2,063,597,568 target bytes;
returning/always transferred 1,224,736,768 peer bytes plus 515,899,392
target bytes. These are profiled mechanism receipts; scoring runs were
unprofiled.

All 216 scoring traces (3456 scored requests, 3672 generations including
priming) passed token-parity, cache-hit, arrival-jitter, non-overlap, and
absolute 100 ms TTFT checks. The maximum scored TTFT was 79.82 ms. The
conditional policy retained in one third of its balanced cells and
triggered six profile-witnessed cascade cells per target family across
three processes. Conditional policy mean net gain versus `never` was
3.40 ms for both families, below the frozen 5 ms floor; it was worse than
`always` by 6.20 ms (1968 tokens) and 6.49 ms (2000 tokens). Same-action
noise averaged 2.94 and 2.28 ms, respectively. Correct-safe cells showed
larger gains (13.82 and 13.58 ms), but several cells exceeded the frozen
5 ms background-tail margin (worst observed increase: 7.41 ms). Even the
false-safe returning-prefix cells remained positive versus `never` on
four-window summed latency (5.28 and 7.03 ms on average); later avoided
target misses outweighed the profiled return-path transfers in this
specific horizon. Therefore neither family qualified the conditional
policy for deployment, despite passing the absolute TTFT SLO.

The result supports a narrow conclusion: the returning-prefix cascade is
real, and a wrong “no earlier return” signal can still retain the target
while imposing measurable peer and first-cycle target readbacks. In this
four-window horizon, the conditional policy did not beat the fixed
`always` comparator after costs, and its balanced-grid gain did not clear
the practical/noise floor. This is not evidence about LLM forecast
quality; no planner was called.

### Trace-recorded continuation timing audit

`scripts/audit_edge_agentic_continuation_prevalence.py` audits the pinned
MLCommons Edge Agentic trajectory already present in the offline replay
artifact. It verifies the source and replay digests, the completed request
event gate, and each tool-delay event against the replay audit before
summarizing waits. The generated receipt is
`benchmark_results/edge-agentic-continuation-prevalence-v1/summary.json`;
the script intentionally emits no prompt, tool content, or session identifier.

This is one workflow family (`pallets__flask-5014`), not four independent
workflows: all four local smoke artifacts use the same upstream trace and
digest. The trace contains 26 recorded tool waits, each followed by an
assistant-generation turn. The recorded waits sum to 6.661 s; median is
58.793 ms, nearest-rank P90 is 146.535 ms, and maximum is 2,877.338 ms.
Eighteen of 26 waits (69.2%) are at most 100 ms, 24 (92.3%) at most 250 ms,
and all 26 at most 5 s. These describe only the selected trace's recorded
tool-delay field; local replay request gaps passed the existing lower-bound
check.

This does **not** estimate population continuation prevalence, KV hit
probability, eviction probability, or the chance that a displaced peer
prefix returns before the target resumes. The trace lacks KV block identity
and eviction events, and the 26 waits are clustered in one workflow. Thus
the short waits challenge the synthetic four-window timing assumptions but
do not justify a retention horizon or deterministic cost threshold.

The next data gate is a multi-workflow, multi-session trace cohort with
request timestamps, session lineage, prefix/block identity, and enough
interleaving to replay cache capacity and eviction. The public
FreeInference agentic trace is a suitable candidate for that gate, but the
current runner could not reach Hugging Face (`Network is unreachable`).
Until the trace is locally available and its schema/license are pinned,
do not promote this single-workflow audit to prevalence evidence or launch
the planner comparison.
