# SGLang C: repeated resume readbacks

The previous [confirmation](SGLANG_CUTOVER_CONFIRMATION.md) did not resolve
one resume's benefit above the same-pool process drift. This experiment tests
whether a larger number of affected resumes adds up in the full workflow,
with the same device pools (4,096 and 8,192 slots).

Each workflow has four rounds of four serial GPU requests. Each round
primes a distinct resume prefix, issues two distinct pressure requests,
and resumes. A dose of zero moves both pressure requests before each
prime; a dose of four leaves them between prime and resume in every round.
The request multiset, token IDs and 160 ms pause after each prime are
unchanged. The pause can overlap the pressure requests, so the primary
contrast is the interaction, `(small − large)₄ − (small − large)₀`,
not the raw difference between the two workflow layouts.

The benchmark resets caches before each workflow, outside the timed
window. A bounded retry for a busy cache reset was added after the
first attempt stopped before collecting any holdout measurements. No
scoring or workload definitions changed between those attempts.

The mechanism gate uses Nsight Systems at 1,472 tokens. A result requires
H→D transfers of at least 4 KiB per recorded copy in all four small-pool
pressured resume windows and none in either control. GPU kernel coverage
is checked for each window. Timing uses fresh unprofiled processes and
holdout lengths 1,440 and 1,504, with ABBA and BAAB orders, dose
counterbalancing and same-pool interaction controls. Every family must
show exact output parity, whole-workflow latency at or below 4 s, and
resume first token within 100 ms of dependency release. Both order-specific
interactions must exceed the larger of the previous 4.83 ms empirical
threshold and all observed same-pool interaction magnitudes. This is a
mechanism gate, not a statistical confidence interval.

## Results

The final run passed the mechanism gate. Each of the four pressured resume
windows in the 4,096-slot arm recorded 182 MiB of H→D copies; neither the
unpressured windows nor any large-pool resume window recorded copies of
4 KiB or larger. This independent profile does not measure holdout copies.

| Holdout length | Extra large-pool savings at dose four, by pair order | Direct dose-four savings, by pair order |
| ---: | ---: | ---: |
| 1,440 | 5.65 / 6.20 ms | −1.02 / +6.74 ms |
| 1,504 | 4.43 / 5.35 ms | +14.77 / +6.13 ms |

Both families passed the SLO and token-parity gates. The prior 4.83 ms floor
remained binding (the largest local same-pool interaction was 2.20 ms).
One of the four interaction estimates fell below the frozen threshold,
so confirmation failed. A positive interaction measures how the pool
contrast changes with dose; it does not itself establish a positive
deployment effect or net return.

The final run included 48 scored unprofiled workflows and eight harness
warm-up workflows, plus four profiled calibration workflows. It completed
962 generation calls excluding the ten automatic server warm-ups. No
planner was called and no new cutover was charged or measured.

Results: `benchmark_results/sglang-readback-dose-v2/{mechanism,summary}.json`.

```bash
python scripts/run_sglang_readback_dose.py \
  --model <local-snapshot> --out-dir <fresh-dir>
```
