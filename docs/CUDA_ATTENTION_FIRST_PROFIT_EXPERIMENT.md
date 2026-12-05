# Causal attention: budgeted backend discovery

This transfers the [transpose discovery protocol](CUDA_SPEND_FRONTIER_EXPERIMENT.md)
to a Transformer prefill operator. The deployment decision is whether to
replace cuDNN with the Flash backend of PyTorch SDPA. Each call restricts
SDPA to the requested backend; neither a fallback nor an LLM is used.

The test fixes batch 1, eight heads, head dimension 64, FP16 Q/K/V, causal
self-attention, and no dropout, on one RTX 5060 Ti. Each recorded sample
checks an output against an explicit FP32 masked softmax/matmul reference
(TF32 disabled, absolute and relative tolerances both 0.003). CUDA event
timings average 20 invocations; measured wall debits also include the
warmup, synchronization, and correctness checks inside each paid sample.

## Two accounting scopes

- **Cold pilot:** no warmup outside the charged campaign. At each of the
  12 calibration lengths the first measured short-plus-confirm campaign
  exceeded 200 ms; the other two did not. Leave-one-length-out replay found
  no qualifying first switch at the maximum cap. This pilot stopped before
  evaluation. It did not isolate the source of the first-call overhead.
- **Warm run:** both backends and the per-shape workspace are initialized
  before charging any probe. The 40 ms cap was selected from separate
  calibration: six physically profitable confirmations fit at 40 ms, half
  the 12 that fit at 200 ms. This is a physical headroom check, not proof
  that the historical prefilter admits those opportunities: leave-one-length-out
  replay had zero hits at the 40 ms cap.

The warm run freezes this cap, 160,000 reuses, per-shape forecasts, and eight
disjoint four-length queues before collecting evaluation receipts. Each queue
is replayed for three timing/input seeds. The stage-aware rank estimates
realizable gross minus wall debits by replaying the observed short/full
cost and selection outcomes of nearby calibration receipts under the
remaining budget. It pays for unsuccessful short or full stages in the
estimate. The alternatives rank by historical net divided by reserve,
fixed ascending shape, or cheapest reservation. All four share the same
gates and differ only in order. Abstention is the zero-cost baseline.

Deployment outcomes use an independently timed campaign with new input
seeds, collected after freezing all decisions. The first profitable switch
is a switch whose held gross exceeds its own acquisition and confirmation
fees; its debit includes earlier failed measurements. Net benefit charges
all paid stages across the queue and includes losing switches. This is a
replay using physically recorded CUDA receipts, not live resource admission.

## Findings

| Policy | Replays with profitable switch | Median first debit, hits only | Mean spend / net per queue |
| --- | ---: | ---: | ---: |
| Stage-aware EV | 4/24 | 28.14 ms | 10.45 / +11.02 ms |
| Historical rank | 4/24 | 28.14 ms | 10.45 / +11.02 ms |
| Fixed / lowest reserve | 4/24 each | 28.14 ms | 10.45 / +11.02 ms |
| Abstain | 0/24 | — | 0.00 / 0.00 ms |

There was at most one initially admissible size in each queue: three
queues had one, five had zero. The four purchasing policies therefore made
identical purchases and switches. The zero paired delta is an identification
failure for ranking, not evidence that the ranking rules are equivalent.
A hindsight audit using measured fees and independent gross finds only four
individually profitable, confirmation-positive states within the cap, all
four selected by each policy. No observed budget overrun occurred.

All nine approved switches were tested independently; five became losses.
For example at length 307, the deployment campaign put cuDNN at about
29.72 µs in one seed, versus 10.85–10.89 µs in the other two. Flash moved
from about 26.32 to 13.44–13.47 µs, and the ranking reversed. Collection
order and input seed changed together across the relevant observations, so
these measurements do not identify a cause or establish input dependence.

The next experiment should first hold Q/K/V fixed, counterbalance which backend
executes first, and interleave fresh confirmation and audit blocks. Log
backend kernel identities and GPU clocks to test whether the observed timing
regime recurs. Only then freeze queues with at least two admissible choices
and rerun the ranking comparison. The objective is not to adjust the test
cap after seeing which method wins.

## Reproduce

```bash
python scripts/run_cuda_first_profit.py --output benchmark_results/cuda-attention-first-profit-rerun
pytest -q tests/test_cuda_*.py
```

Artifacts: `benchmark_results/cuda-attention-first-profit-20261204` (cold
calibration only) and `benchmark_results/cuda-attention-first-profit-warm-20261204`
(protocol, calibration, frozen design, receipts, decisions, holdout and audit).
The warm evaluation has 2,688 probe/confirmation and 2,304 holdout timing
records, each with a checked output. All 111 CUDA-focused tests passed.
