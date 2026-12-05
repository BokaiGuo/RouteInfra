# CUDA Operator Factor-Choice Replay

## Research question

Does an explicit factor-first choice structure improve probe selection over a
flat probe menu when the model sees the same calibration evidence, can select
the same actions, and receives one model call per decision?

This operationalizes the SPARK-inspired distinction between choosing *what
factor to change or inspect* and choosing *how to realize that choice*. Here,
the two factors are:

- `operator_variant`: Flash versus cuDNN, with invocation policy held fixed;
- `invocation_policy`: eager versus CUDA Graph, with backend held fixed.

Each factor has two child probes. Both arms also have the same stop action.
`factor_first` emits the factor before a constrained child probe; `flat` emits
the probe before its associated factor. The response schema enforces that the
factor and probe agree. Both arms use one local-model request, the same
temperature, output cap, calibration evidence, probe menu, target sizes, and
reuse assumption.

## First-principles rationale

A factor abstraction is useful only if it changes a decision or reduces the
cost of obtaining one. Merely adding a factor label to a configuration does
not establish either property. Therefore this replay measures:

1. whether the chosen probe differs between arms;
2. whether the probe changes the deterministic deployment decision;
3. net value after charging measured probe, confirmation, and graph-capture
   costs.

The model never sees the search or holdout receipts. After the model chooses a
probe, the evaluator replays that probe with existing search receipts, updates
only the measured cells in calibration-based latency estimates, and chooses
the predicted fastest configuration. Holdout receipts are used only to score
that frozen choice.

## Data and execution

- GPU: NVIDIA GeForce RTX 5060 Ti, UUID
  `4e8973ff-0278-53f3-2bae-2615d461e441`.
- Local model: `qwen2.5-coder:7b`, digest
  `dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364`.
- 6 shape queues × 3 evaluation seeds = 18 paired decisions per arm.
- 36 model calls total; temperature 0, maximum 96 generated tokens.
- Reuse horizon: 512,000 invocations per shape.
- Source receipts: `benchmark_results/cuda-attention-mode-ranking-20261204-v6/`.
- Run output: `benchmark_results/cuda-operator-factor-choice-replay-20261204-v3/`.

The v6 holdout was analyzed in earlier experiments. This is an exploratory
receipt replay, not independent confirmation. Search costs are charged as
whole per-mode campaigns; these include more measurements than the
counterfactual minimum for some probes. Model serving latency and token counts
are reported separately and are not converted to GPU execution time.

## Results

Both arms produced 18/18 valid decisions. Every pair selected the same
deterministic deployed configuration on every shape: CUDA Graph + cuDNN,
for 72 scored shape decisions per arm. All selected holdout samples and the
charged search/confirmation samples passed their recorded correctness checks.

| Measure, per queue/seed decision | Flat | Factor-first |
| --- | ---: | ---: |
| Selected `invocation_flash` probe | 12/18 | 18/18 |
| Selected `operator_graph` probe | 6/18 | 0/18 |
| Mean gross holdout savings vs eager + Flash | 1.80263 s | 1.80263 s |
| Mean short-probe wall cost | 0.04090 s | 0.04755 s |
| Mean full-confirmation wall cost | 0.16316 s | 0.16316 s |
| Mean capture cost | 0.51819 s | 0.51819 s |
| Mean net value | **1.08038 s** | **1.07372 s** |

Paired factor-first minus flat net value was `−0.00666 s` per decision:
12/18 ties, 6 negative, 0 positive. A descriptive bootstrap over only six
queue clusters gave a 95% interval of `[-0.01333, 0.00000] s`; it includes
zero and should not be treated as confirmatory inference.

The deployment choice did not change. Flat selection sometimes chose the
cheaper `operator_graph` probe, while factor-first always chose
`invocation_flash`; because the former's measured short campaign was cheaper
in these receipts, flat had a small accounting advantage. This does not show
that flat search is generally better. It shows that the current factor-first
prompt framing did not improve deployment and was slightly less efficient
under this particular acquisition-cost schedule.

The model used on average 753 prompt-evaluation tokens in the flat arm and
766 in the factor-first arm; completion counts were about 31–32 tokens.
Model-call wall time averaged 1.314 s and 1.384 s respectively. These small
differences are recorded but are not part of GPU net value.

## Interpretation and next experiment

This result does **not** validate a general benefit from SPARK's `OPERATOR`
abstraction. It gives a useful negative result for this narrow setup:

- Factor-first ordering did not change any deployed configuration.
- The factor-first arm did not discover a more profitable probe.
- Its slightly lower net estimate came from probe-acquisition accounting, not
  a worse measured kernel choice.
- With six workload clusters, the interval is too wide to establish a
  reproducible difference.

The next experiment should use fresh, prospectively measured queues and a
probe menu in which the factor choice can change which child actions are
available or their evaluation scope. Keep a flat arm with exactly the same
information and candidate union, use matched prompt-token budgets, and freeze
the action and scoring rules before collecting outcomes. A stronger endpoint
is not merely the selected factor: it is whether factor-first increases
correctly predicted deployment switches per unit of *actual* probe cost on
untouched shapes.

## Reproduction

```bash
python scripts/run_cuda_operator_factor_choice_replay.py \
  --run-dir benchmark_results/cuda-attention-mode-ranking-20261204-v6 \
  --output-dir benchmark_results/cuda-operator-factor-choice-replay-20261204-v3 \
  --model qwen2.5-coder:7b
```

The output directory must not already exist. The script writes
`decisions.json` and `report.json`; raw model rationale is not retained.
