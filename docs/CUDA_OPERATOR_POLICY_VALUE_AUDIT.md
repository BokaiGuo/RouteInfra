# CUDA attention operator/policy factor-value audit

This is a post-hoc decomposition of the real v6 CUDA receipts. It asks how
much latency value is associated with changing the operator implementation,
changing the invocation policy, and changing both, relative to one common
parent configuration: Flash attention under eager invocation.

It is not a new holdout, not a prospective policy comparison, and not evidence
that factor-first search works. The v6 measurements are reused here only to
establish whether the proposed factors are separable enough to justify a
factorized follow-up experiment.

## Estimands

For each paired `(shape, seed)` context, the audit computes:

- Operator-only effect: `Flash/eager latency - cuDNN/eager latency`.
- Invocation-only effect: `Flash/eager latency - Flash/Graph latency`.
- Combined effect: `Flash/eager latency - cuDNN/Graph latency`.
- Interaction: `combined - operator-only - invocation-only`.

All latency differences are positive when the alternative is faster. The
scenario net value multiplies the per-call gain by the protocol's assumed
reuse count and subtracts the measured Graph capture cost for Graph actions.
It does not charge other lifecycle or serving costs.

## Result

On the 72 paired holdout contexts from v6, at its assumed 512,000 reuses:

| Action from Flash/eager | Mean latency gain | Mean gross reuse value | Graph capture charge | Mean net scenario value |
| --- | ---: | ---: | ---: | ---: |
| Change operator to cuDNN, stay eager | +0.349 µs/call | +0.179 s | 0 | +0.179 s |
| Keep Flash, change invocation to Graph | +0.205 µs/call | +0.105 s | 0.065 s | +0.041 s |
| Change to cuDNN and Graph | +0.880 µs/call | +0.451 s | 0.065 s | +0.386 s |

The mean interaction is **+0.326 µs/call**: the joint change gained more than
the sum of the two isolated changes in this measured setup. This is a
descriptive interaction for one GPU, one operator, one dtype, the sampled
shape range, and these invocation semantics. It is not a general hardware
claim.

## Research implication

The operator/action abstraction should be a conditional search space, not a
strictly additive hierarchy. “Choose a factor, then choose a value” is useful
for controlling the proposal, but the value of a factor can depend on the
parent configuration and previously selected factors. The next prospective
experiment should therefore compare, under equal measurement budgets:

1. Flat probe selection over the same legal actions.
2. Factor-first selection, then a value conditional on that factor.
3. Random factor selection with the same conditional value chooser.
4. Fixed factor order.
5. Abstention.

After the first probe, each policy must choose a second probe or stop using
only the evidence observed so far. Keep operator and invocation changes
isolated in the action contract; allow a combined action only as a separately
declared interaction probe. Histories should be bucketed by GPU/runtime,
operator semantics, shape family, dtype, and invocation/residency context.
Cross-bucket receipts may nominate experiments but must not authorize a
deployment switch.

The confirmatory outcome should use fresh shape families and independent
holdout timing. Charge every acquired probe, graph capture, confirmation,
failed action, and policy/model overhead. Report net value, missed profitable
switches, incorrect switches, and probe spend separately. LLM factor-choice
claims additionally require equal model-call/token budgets and must be
reported separately from deterministic controller baselines.

## Reproduction

```bash
python scripts/audit_cuda_operator_policy_value.py \
  benchmark_results/cuda-attention-mode-ranking-20261204-v6
pytest -q tests/test_cuda_operator_policy_value_audit.py
```

The machine-readable result is written next to the source receipts as
`factor_value_posthoc.json`. It contains the input hashes and per-context
values. No plots are generated.
