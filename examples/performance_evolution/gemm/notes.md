# GEMM oracle calibration · 2026-12-02

Question: can the empirical evaluator distinguish identical code, a correct
loop interchange, and a loop that silently drops one term? This is a
measurement experiment, not an evaluation of the language model.

Both executables use GCC `-O3 -march=native`. The trusted driver initializes
unsigned 32-bit matrices; its checker compares the hash of the *whole*
output with the frozen reference on every invocation, including the timed
384×384 case. Additional correctness and integration cases use other sizes.
This is finite-input differential testing, not an equivalence proof.

| Pilot | Null | Loop interchange | Dropped term |
|---|---:|---:|---|
| 01: nine fixed-order pairs, ratio of medians | 1.781× | 1.001× | rejected before timing |
| 02: CPU 2, thirty balanced randomized pairs, median paired ratio | 1.000× | 1.240× | rejected before timing |

Pilot 01 failed its prespecified null band (0.85–1.15) and positive
threshold (1.25); the conditional model call was skipped. Its sample times
clustered around 64 and 114 ms. Pilot 02 is a **new protocol**, not a retry
under the original threshold. It uses equal work on both sides of each pair,
a warmup-derived batch size and a seeded paired bootstrap. The null log-ratio
interval had to contain zero; the positive lower bound had to exceed
log(1.15). Both passed. Several variables changed together; these pilots do
not isolate which intervention made the difference. Process startup, output
verification and timer quantization remain in these timings; the bootstrap
does not account for systematic error. Null non-rejection alone does not
demonstrate equivalence. The handwritten positive control is not a model win.

Reproduce pilot 02 from the checkout root on a host where CPU 2 is available:

```bash
taskset -c 2 python -m scripts.calibrate_evolution_gemm benchmark_results/gemm-new-run
```

Use a fresh directory. `receipts.sqlite3` contains the protocol, compiler,
oracle digest, stage receipts and individual timings; `summary.json` gives the
gate decision. Next comparison: fix this protocol and compare a direct patch
proposer against diagnostic-card ReAct with the same model, call/token budget
and correctness gate. Include failed patches in the denominator and remeasure
the selected candidates on fresh inputs.

## Paired feedback ablation · pilot 01

Run `taskset -c 2 python -m scripts.evolve_feedback_trial benchmark_results/feedback-new`
from the checkout root. The original run is in `benchmark_results/feedback-ablation-01`.
Three model seeds (11, 22, 33) share the first proposal within each pair.
Each arm has one revision, the same sampler seed and generation cap; only the
feedback arm sees measured speedup, interval and admission status. The direct
arm is blind during generation, **not** during final candidate selection.
Both arms submit a complete replacement for the single editable file. This
isolates observation-conditioned revision, not the entire ReAct search agent.

There were nine physical model calls: three shared and six independent
revisions. All produced buildable source; each arm had one incorrect revision.
For each seed the two final choices had identical artifact digests, despite
sometimes selecting different trial IDs. Seeds 11 and 22 stayed at 1.000×;
seed 33's shared first proposal interchanged the loops, achieving 1.231× on
the combined unseen workload. No revision produced an additional held-out
win (gate: lower paired bootstrap bound > 1.15×). Held-out repetitions on an
identical artifact reuse one receipt; they are not independent model trials.
Timing includes the sandbox, subprocesses and full-output checks.

Direct vs feedback used 1,383 vs 1,587 logical input tokens and 974 vs 960
generated tokens including shared calls. Equal caps do not imply equal actual
inference cost. This pilot has only one algorithm and three paired seeds;
no inference about general ReAct superiority or equivalence follows.

## Fixed-parent access-order feedback · pilot 01

Reproduce: `taskset -c 2 python -m scripts.evolve_locality_trial benchmark_results/locality-new`.
The six paired sampler seeds each started from the reference source. The
timing-only observation was 166.42 ms for four products at size 384. The other
arm also received a description of contiguous vs strided inner-loop traversal
and the measured control time (116.36 ms), but no control code. The twelve
calls used the same per-call budget. All failures stayed in the denominator.

On the fresh held-out batch (sizes 353 and 416), the timing-only revisions
won 0/6, with two correctness failures. Contrast revisions won 3/6 (seeds
11, 55, 66), with three correctness failures. All three wins were identical
source, 1.231× end-to-end: one measured artifact, not three optimizations.
The search-selected fallback outcomes were also 0/6 vs 3/6. This tests the
bundle of a mechanism hint and its measured effect. Distinguishing these
requires giving the same hint to both arms and varying the evidence only.
Raw protocol, prompts' observation fields, receipts, frozen choices, proposal
sources and results: `benchmark_results/locality-feedback-01`.

## Active probe pilot · 2026-12-02

`taskset -c 2 python -m scripts.evolve_probe_trial benchmark_results/probe-new`
starts from the unchanged local-accumulator parent. Twelve scheduled trials,
three matched seeds, one planning call (128-token cap) and at most one patch
call (768). C chooses a probe; R receives a seeded random assignment. Both
commit a direction before paying for eight order-balanced pairs. A and B have
no probe cost. The size probe changes both stride and tail behavior; neither
probe identifies a unique bottleneck. Only the trusted parent is probed.

| Group | Patches generated | Passed finite checks and timed on holdout | New wins / scheduled | Fallback wins |
|---|---:|---:|---:|---:|
| A: timing | 3 | 0 | 0/3 | 0/3 |
| B: timing + compiler/stride diagnostics | 2 | 0 | 0/3 | 0/3 |
| C: B + chosen probe | 3 | 2 | 0/3 | 0/3 |
| R: B + randomly assigned probe | 3 | 1 | 0/3 | 0/3 |

B-33 failed planning (`vectorization` instead of the allowed `simd`); no retry.
All six C/R probe results reached the patch step. C selected the vectorization
toggle three times; disabling it reduced parent kernel time by 11–12.5% at
n=384. C-33 predicted “similar”, observed “faster”, and did not implement the
planned SIMD change. Instead its only substantive edit was `sum % UINT32_MAX`.
This passed the finite checks at ~1× but is wrong for `sum == UINT32_MAX`.
C-22 and R-33 reproduced the parent. Thus the pilot shows a falsified prediction,
not beneficial belief revision. Future trials should include modular-arithmetic
boundary inputs and require two distinct conditional actions before the probe.
Archived results were not rescored after source inspection.

## C-33 patch-only replay

Run `taskset -c 2 python -m scripts.replay_c33_patch benchmark_results/history-replay-01 benchmark_results/c33-new`.
Reuse the same confirmed prediction (ratio 0.8991), blocking commitment and
other historical example. Rotate the three renderings over three paired seeds
(1033 is the original). Raw and outcome-first contain identical fields in a
different order. Receipt-only replaces **only** the failed example's source
with its hash, so its prompt length differs. No additional planning or probes.

In run `c33-patch-01`, raw and outcome-first each reproduced the identical
failed source 3/3 times. Receipt-only did so 0/3 times. Manual inspection
against the preregistered tile-loop rubric: all nine were plain inner-loop
unrolls with no tile traversal (the three receipt-only revisions used widths
4, 8 or 8). All nine failed correctness before timing. Byte-level novelty
was therefore not evidence of a change in optimization strategy. This is a
single decision point; it does not estimate a general copying rate.

## C-33 action status

Run `taskset -c 2 python -m scripts.replay_c33_patch benchmark_results/history-replay-01 benchmark_results/c33-status-new --action-status`.
The only within-pair prompt change was appending `initial_action_status:
superseded_by_selected_action`. Both action names remained visible. All twelve
proposals failed correctness. Source inspection found no tile traversal in any
proposal. Exact copies of the known failed source: raw history 3/3 in both
conditions, receipt-only history 0/3 in both. The primary paired difference
was zero in each stratum. This does not test removing old actions or whether
the model can implement blocking from a clean, explicit instruction.

## Equal wide-edit budget · 2026-12-03

`taskset -c 2 python -m scripts.replay_scope_allocation benchmark_results/feedback-ablation-01 benchmark_results/scope-new`
replays two frozen parents per seed with one body edit and one RHS-only edit.
The history rule spends the body edit on the lower historical speedup
(accumulator); the sole nonidentity permutation spends it on the interchanged
parent. No repairs. The handwritten tiled control passed wide and failed narrow
admission; the unrolled control was wide-admissible but not tiled. Both passed
the numeric checks. Tiling attribution below is manual source inspection:

| Allocation | Explicit i/j tiles in wide slots | Correct tiles | Correct tiles with lower speedup bound >1.15, all slots |
|---|---:|---:|---:|
| Lower historical speedup first | 2/3 | 2/3 | 0/6 |
| Swapped | 3/3 | 1/3 | 1/6 |

The swapped winner (1022) was 1.231× relative to the **interchanged parent**.
The two other swapped wide proposals had real bounded tile traversal but
failed build (1033) and correctness (1011). The two correct accumulator edits
were ~1.00×. Among narrow slots five proposals were unchanged and one violated
scope. With two parents this comparison cannot demonstrate a general ranking
advantage. End-to-end process timings remain subject to quantization.
