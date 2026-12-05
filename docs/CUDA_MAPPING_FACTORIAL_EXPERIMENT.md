# CUDA work-granularity × block-mapping experiment

**Run date:** 2026-12-03
**Status:** real-GPU factorial characterization on one elementwise kernel. This
is not an LLM search result and does not support general CUDA performance claims.

## Why this was the next experiment

The previous run found that width-4 remained slow after moving the tail checks
out of its common path. Therefore, the next falsifiable question was whether
the width-4 penalty was robust to launch mapping, or whether it interacted
with the number of threads in each block. A one-factor width sweep at only one
block size could not answer that.

This experiment crosses:

- items processed per thread: 1, 2, 4, 8;
- threads per block: 64, 128, 256.

The operation, source template, compiler flags, input generator, correctness
oracle, and timer are fixed. The total grid size is the ceiling of
`n / (items_per_thread × threads_per_block)`. This changes work granularity
and launch mapping together in a declared 2-factor design; it does not pretend
to isolate an abstract “vectorization” variable from all machine effects.

## Protocol

The exact runner, CUDA source, binary, 720 timing rows, 12 NCU CSV profiles,
and machine-readable receipt are in
`benchmark_results/cuda-mapping-factorial-final-20261203/`.

- Device: GeForce RTX 5060 Ti, driver 595.99.02; CUDA compiler 13.0.
- Search size: 1,048,576 elements.
- Holdouts: 1,048,579 and 524,287 elements.
- Twenty randomized-order paired repetitions per configuration and size.
- Each sample averages 256 CUDA-event-timed launches after warmup.
- Search selection uses only the median latency at the search size; holdouts
  are measured separately and do not affect selection.
- All 12 configurations passed exact output checks and Compute Sanitizer
  memcheck at the non-divisible tail size 513.
- NCU 2026.4 collected one profile per configuration at the search size.

The bootstrap intervals below resample paired ratios. They quantify
resampling variability of these samples, not clock drift, thermal state, other
systematic error, or run-to-run variation across independent machines.

## Results

Median event time in microseconds; columns are items per thread.

| Size | Threads/block | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|---:|
| Search 1,048,576 | 64 | 13.214 | 7.956 | 14.643 | 28.293 |
|  | 128 | 6.608 | 8.034 | 14.538 | 28.237 |
|  | 256 | 6.622 | 8.180 | 14.440 | 28.160 |
| Holdout 1,048,579 | 64 | 13.214 | 7.961 | 14.688 | 28.439 |
|  | 128 | 6.614 | 8.052 | 14.568 | 28.333 |
|  | 256 | 6.630 | 8.168 | 14.478 | 28.551 |
| Holdout 524,287 | 64 | 6.921 | 4.512 | 7.746 | 14.520 |
|  | 128 | 3.709 | 4.473 | 7.673 | 14.476 |
|  | 256 | 3.683 | 4.568 | 7.642 | 14.783 |

The search-only selection was `items_per_thread=1, threads_per_block=128`
(6.608 µs). It was also the fastest median at holdout size 1,048,579
(6.614 µs). At size 524,287, `items=1, threads=256` was the fastest median
(3.683 µs), only about 0.7% below the selected configuration's 3.709 µs; this
small difference was not preregistered as practically meaningful.

The within-block paired ratios show an interaction:

- At 128 threads/block, width 2 reached 0.823x the speed of width 1
  (95% bootstrap CI `[0.8223, 0.8229]`), and width 4 reached 0.455x.
- At 64 threads/block, width 2 reached 1.661x the speed of width 1
  (95% CI `[1.6602, 1.6614]`), while width 4 reached 0.903x.
- The width-2 advantage over width-1 at 64 threads/block replicated at both
  held-out sizes. However, the width-2/64 configuration remained slower than
  the search-selected width-1/128 configuration.

Thus, “more elements per thread” is not a universally good or bad action:
its measured effect depends on launch mapping. Width 4 and 8 remained slower
than width 1 at 128/256 threads per block. Do not interpret the narrow
bootstrap intervals as evidence of broad repeatability beyond this device and
protocol.

NCU metrics provide a diagnostic view, not a unique explanation. For example,
at the search size, NCU reported achieved occupancy 51.35% for
`items=1, threads=64` and 79.64% for `items=2, threads=64`; the corresponding
event medians were 13.214 µs and 7.956 µs. That is consistent with a mapping
effect, but does not establish occupancy as its cause. All normalized metrics
and raw CSVs are retained in the receipt directory.

## Interpretation and research consequence

The previous tail-predicate explanation was insufficient: work distribution
and launch mapping materially change the result, and their interaction means
that a hardware diagnosis must identify the exact context in which it applies.
The selected configuration survived the first independent size holdout, but
the smaller holdout preferred a nearby block-size choice. This is evidence for
shape-conditioned tuning, not a claim that the search learned a policy.

The next LLM experiment should reuse this measured decision surface, not expose
only one counter snapshot. From a frozen parent and equal proposal budget,
compare model actions under:

1. timing only;
2. the same timing plus raw NCU counters;
3. the same evidence plus a structured, explicitly uncertain interpretation
   of the width × block-size interaction.

Score whether the model selects or implements a configuration that improves
the hidden-size objective, and whether its stated hypothesis matches the
observed interaction. This would test evidence-conditioned decision quality;
the current factorial alone does not.

## Reproduction

```bash
python -m scripts.run_cuda_mapping_factorial \
  benchmark_results/cuda-mapping-factorial-new \
  --pairs 20 \
  --ncu /home/gbk/.cache/routeinfra/nsight-compute-2026.4/pkg/ncu
```

The script stores all inputs and outputs in a new directory and refuses to
overwrite an existing run.
