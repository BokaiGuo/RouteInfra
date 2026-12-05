# CUDA Attention: operator factor, invocation policy, and probe ranking

This experiment applies a [SPARK-inspired](https://proceedings.mlr.press/v306/liu26cm.html)
separation of concerns to a real CUDA operator choice. It does not reproduce
SPARK or evaluate an LLM.
The experiment has three independently named objects:

- **Operator variant:** PyTorch SDPA cuDNN attention or Flash attention.
- **Invocation policy:** eager host-fed calls or CUDA Graph replay. Graph
  capture is further divided into a newly captured challenger and an already
  resident graph.
- **Search action:** select the next shape-specific measurement, confirm it,
  or stop under a wall-clock budget. An action proposes evidence; it never
  directly deploys a backend.

The key distinction is that these dimensions are measured together but not
collapsed into one global score. Every shape and seed uses the same Q/K/V
values in eager and Graph modes. Both backends are timed in both modes, so
the `backend × invocation-policy` contrast can be estimated. A route decision
is still based only on receipts from its target invocation policy.

## Frozen protocol and calibration gates

The run is on one NVIDIA GeForce RTX 5060 Ti, driver 595.99.02, PyTorch
2.8.0+cu128 / CUDA 12.8. It uses batch 1, eight heads, head dimension 64,
FP16 causal self-attention, no dropout, and an explicit FP32 reference with
TF32 disabled and `atol=rtol=0.003`. Timing uses CUDA events and every
recorded result is checked against the reference.

The selected direction for this run is Flash incumbent → cuDNN challenger
in all three strata. This followed disjoint calibration pilots: fresh
short-length data showed the eager direction can reverse with shape; the
805–945 pilot showed 160,000 reuses could not support two admissible
choices in every queue. The main run uses the previously studied
512,000-reuse horizon and fresh calibration shapes 724–794. Runs `-20261204`
through `-v5` are retained as exploratory pilots; their outcomes informed
the sequence of protocol refinements. This `-v6` run uses new calibration,
search, and holdout shapes, but should be described as a sequential
replication, not a preregistered independent study. Within this run,
decisions were frozen before its separate holdout was collected.

There are six held-out queues of four shapes each (723–759) and three seeds.
For each deployment stratum, calibration independently freezes the smallest
budget in the preregistered grid that leaves at least two individually
admissible probes in every queue. Budgets are not pooled because a fresh
Graph capture has a different acquisition cost from an eager probe or a
resident Graph replay. The resulting caps were:

| Stratum | Budget per queue | Initially admissible choices in each queue |
| --- | ---: | ---: |
| Eager | 45 ms | 4 |
| Graph, challenger capture charged | 200 ms | 4 |
| Graph, both graphs resident | 75 ms | 4 |

For the capture-charged stratum, the challenger’s capture, first replay, and
correctness check are debited when acquired. The incumbent graph is treated
as already resident. The resident stratum uses the same measured receipts
but treats capture as sunk. Inputs, FP32 reference construction, process
startup, backend library loading, and warm-up are excluded; this is not a
full cold-start benchmark.

The action policies are abstain, fixed shape order, cheapest reservation,
historical receipt rank, and stage-aware expected value with a stop action.
Each gets the same frozen plans, receipts, per-stratum budget, and independent
holdout. Held-out net value charges every acquired short and full measurement
and credits a switch only when its held-out latency saving exceeds all fees.

## Results

### Backend × invocation-policy interaction

The factorial analysis compares cuDNN-minus-Flash latency on the exact same
Q/K/V per shape and seed. Negative values mean cuDNN is faster.

| Contrast | Mean latency difference |
| --- | ---: |
| Eager: cuDNN − Flash | −0.490 µs |
| CUDA Graph: cuDNN − Flash | −0.673 µs |
| Eager minus Graph difference-in-differences | +0.183 µs |

The descriptive bootstrap interval for the interaction is `[0.129, 0.273] µs`,
resampling the six queues as clusters (four adjacent shapes per queue). This
is a workload-specific
interaction: eager host submission and a captured batch of 20 calls differ
in more than launch overhead. It is not an isolated causal estimate of
launch cost and should not be generalized to other GPUs, dtypes, shapes, or
attention implementations.

### Probe ranking and cost

There are 18 replay contexts per stratum (six queues × three seeds). Results
below report held-out profitable switches and mean net latency saved per
queue after measurement costs, averaged over seeds.

| Stratum | Policy | Profitable switches | Mean spent per queue | Mean net benefit per queue |
| --- | --- | ---: | ---: | ---: |
| Eager | Fixed / receipt rank | 8/18 | 19.07 ms | +95.62 ms |
| Eager | Cheapest reservation | 8/18 | 19.70 ms | +90.96 ms |
| Eager | Stage-aware EV + stop | 8/18 | 19.69 ms | +88.79 ms |
| Graph, capture charged | Fixed | 18/18 | 113.65 ms | +232.84 ms |
| Graph, capture charged | Cheapest reservation | 18/18 | 113.22 ms | +236.17 ms |
| Graph, capture charged | Receipt rank / stage-aware EV | 18/18 | 113.78 ms | +238.30 ms |
| Graph, resident | All buying policies | 18/18 | 48.08 ms | +298.42 ms |
| All strata | Abstain | 0/18 each | 0 ms | 0 ms |

For eager, stage-aware EV was behind fixed/receipt-rank by 6.83 ms per
queue; the descriptive queue-bootstrap interval was `[-16.13, 0]` ms.
It was behind cheapest reservation by 2.17 ms, interval `[-6.52, 0]` ms.
All buying policies found eight profitable switches, so this run does not
show a decision-quality gain from EV ranking. In the capture-charged Graph
stratum, all buying policies found 18/18 profitable switches. Receipt rank
and EV matched, with only a small spend-adjusted difference from fixed order.
In the resident stratum, all policies selected the same switches. The
challenger capture debit averaged about 65 ms when acquired; the resident
counterfactual spent about 66 ms less per replay on average, but it is not a
cold deployment result.

The principal conclusion is not that stage-aware ranking wins. Under this
high-reuse workload, trying a verified, profitable operator variant creates
value over abstention; ordering policies mostly tie. The factorial contrast
shows a small backend-by-invocation-policy interaction on these exact shapes,
while the route comparison shows little evidence that a more elaborate
ranking policy improves the final decision. Receipts should still include
invocation policy, since the measured backend gap changes with it.

## Evidence volume and limits

- Calibration: 48 process/shape/mode rows, 1,344 timed samples.
- Search receipts: 144 rows, 4,032 timed samples.
- Independent holdout: 144 rows, 3,456 timed samples.
- Every timed output passed the FP32 reference check.
- CUDA-focused tests: 122 passed.
- No LLM call, source-code evolution, NCU counter collection, multi-GPU run,
  or external engine was involved.

These are replayed decisions over real CUDA measurements, not live serving
traffic or a production admission controller. The 512k reuse horizon is a
scenario assumption; no claim is made that every deployment will reuse an
operator variant that many times.

## Reproduce and inspect

```bash
python scripts/run_cuda_attention_mode_ranking.py \
  --output benchmark_results/cuda-attention-mode-ranking-rerun
pytest -q tests/test_cuda_attention_mode_ranking.py \
  tests/test_cuda_wall_budget_transfer.py tests/test_cuda_attention_stability.py
```

The run artifacts are in
`benchmark_results/cuda-attention-mode-ranking-20261204-v6/`:
`protocol.json`, calibration/search/holdout receipts, frozen design and
traces, `audit.json`, `summary.json`, and `factorial.json`. The
queue-cluster reanalysis is `factorial_queue_audit.json`; its script is
`scripts/audit_cuda_attention_factorial.py`. Earlier exploratory runs are
preserved in the sibling dated directories. Collector/replay hashes in the
protocol match the current source; the queue-cluster audit records hashes of
its exact input files.
