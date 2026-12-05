# SGLang C: counterbalanced steady-state confirmation

Follow-up to [the forward cutover measurement](SGLANG_CUTOVER_COST.md).
This experiment separates the steady-state effect of raising the device KV
budget from the already measured cost of deploying that change.

## Frozen protocol

Four previously unused synthetic continuation families (1,600, 1,648,
1,728 and 1,808 input tokens) use the same local model, runtime and
four-request workflow as the pilot. `A` is 4,096 device KV slots and `B`
is 8,192. Each period starts an independent process. Families alternate
`ABBA` and `BAAB`, with one unscored workflow and six scored workflows
per process. The same inputs are used in all four periods of each family.

For each adjacent opposite-pool pair, take the median of six matched
whole-workflow savings (`A − B`). The two same-pool contrasts per family
measure drift between process launches; the largest absolute same-pool
median across all families sets the prespecified empirical noise threshold.
For confirmation, at least three of four families must pass exact output
parity and both incumbent SLOs (100 ms to resume first token, 1,000 ms
whole workflow), and both opposite-order medians must exceed the threshold.
This threshold is an operational check, not a confidence interval.

No profiling ran and no LLM was called. The process launches set up
independent measurement periods; their elapsed time is not a new estimate
of production cutover cost.

## Results

December 6, 2026. None of the four families passed. The empirical threshold
was 4.83 ms, set by the same-pool 4,096-slot comparison at 1,648 tokens.

| Input tokens | A→B savings | B→A savings (A minus B) | Max absolute same-pool drift | Both SLOs |
| ---: | ---: | ---: | ---: | :---: |
| 1,600 | 1.06 ms | 0.04 ms | 0.68 ms | Pass |
| 1,648 | 2.11 ms | 8.61 ms | 4.83 ms | Pass |
| 1,728 | 2.05 ms | 1.93 ms | 1.88 ms | Pass |
| 1,808 | 2.59 ms | 2.53 ms | 0.51 ms | Fail |

All eight cross-pool medians were positive, but no family exceeded the
common threshold in both orders. The 1,808-token family also exceeded the
100 ms resume gate (106.48 ms maximum). Exact output parity held across all
four periods in each family. Sixteen processes completed 96 scored workflows
and 16 harness warm-up workflows (448 GPU generation requests excluding
server warm-ups); 17 SGLang-targeted tests passed.

Keep the directly measured 14.77–15.22 s cutover cost from the pilot, but do
not promote these effect sizes to feedback-study ground truth. A targeted
follow-up would vary the number of affected resumes per workflow at fixed
pool sizes, verify KV readback and its disappearance in a separate profile,
and rerun the full-workflow measurement unprofiled. Testing a stronger
intervention is preferable to loosening the frozen threshold.

## Reproduction

```bash
python scripts/run_sglang_cutover_confirmation.py \
  --model <local-snapshot> --out-dir <fresh-dir>
```

The protocol, raw process-level request receipts, per-family contrasts and
aggregate gate are under `benchmark_results/sglang-cutover-confirmation-v1`.
