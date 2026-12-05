# CUDA SASS-derived hypothesis experiment

**Run date:** 2026-12-03
**Status:** real-GPU, single-kernel mechanism test; negative result for the
specific intervention. It is not an LLM search result or a general CUDA claim.

## First-principles question

The previous RTX 5060 Ti run measured a width-4 elementwise kernel as slower
than a scalar kernel. Its SASS showed scalar loads/stores and per-element
predication. That observation alone does not establish that predicates caused
the slowdown. This experiment intervened on that proposed cause:

- `scalar`: one element per thread;
- `masked_vector`: four elements per thread, each lane bounds-checked;
- `split_tail`: four-element full-vector body, with bounds checks reserved for
  the final partial vector.

The falsifiable hypothesis was that removing per-lane bounds checks from the
bulk path would improve the width-4 candidate while retaining correct tail
behavior.

## Protocol

The final run's exact CUDA source, three compiled binaries, per-pair samples,
NCU CSV, and machine-readable receipt are in
`benchmark_results/cuda-sass-hypothesis-final-20261203/`.

- Device: GeForce RTX 5060 Ti, driver 595.99.02; compiler: CUDA 13.0.
- Search size: `n=1,048,576`.
- Held-out sizes: `n=1,048,579` and `n=524,287`.
- Thirty paired measurements per size; order of all three variants randomized
  within each pair.
- Each reported sample averages 256 CUDA-event-timed launches after warmup.
- The search size is the only selection size. The two held-out sizes are not
  used to select a candidate.
- Exact output checks and Compute Sanitizer memcheck ran at tail sizes 513 and
  1027 for every variant.
- NCU 2026.4.0.0 collected one profile for each variant at the search size.
  NCU durations are diagnostic single-launch observations; paired event timing
  is the performance endpoint.
- A candidate would be promoted only if the lower 95% paired-bootstrap bound
  exceeded 1.05x over scalar. Otherwise the scalar implementation is retained.

This is a finite-input correctness campaign, not a source-equivalence proof.
The bootstrap interval captures resampling variation among observed pairs; it
does not account for systematic error, GPU clock state, or other unmeasured
confounders.

The follow-up factorial experiment varied items per thread and block size,
finding a substantial interaction between those settings. Its protocol and
results are in
[`CUDA_MAPPING_FACTORIAL_EXPERIMENT.md`](CUDA_MAPPING_FACTORIAL_EXPERIMENT.md).

## Results

| Size / split | Scalar median | Masked width-4 median | Split-tail median | Masked vs scalar | Split-tail vs scalar |
|---|---:|---:|---:|---:|---:|
| 1,048,576 / search | 6.608 µs | 14.539 µs | 14.573 µs | 0.4544x [0.4543, 0.4545] | 0.4534x [0.4533, 0.4535] |
| 1,048,579 / held-out | 6.614 µs | 14.572 µs | 14.611 µs | 0.4539x [0.4538, 0.4540] | 0.4526x [0.4525, 0.4527] |
| 524,287 / held-out | 3.703 µs | 7.655 µs | 7.658 µs | 0.4838x [0.4834, 0.4841] | 0.4838x [0.4834, 0.4839] |

The speedup ratio is scalar latency divided by candidate latency; values below
1 mean the candidate is slower. All three variants passed exact output checks
and memcheck on both non-multiple-of-four tail sizes.

NCU collected these single-launch measurements at `n=1,048,576`:

| Variant | Duration | DRAM throughput | L2 throughput | SM throughput | Achieved occupancy |
|---|---:|---:|---:|---:|---:|
| Scalar | 13,088 ns | 72.78% | 33.49% | 28.17% | 73.81% |
| Masked width-4 | 17,600 ns | 54.11% | 84.49% | 11.55% | 82.30% |
| Split-tail width-4 | 17,248 ns | 55.16% | 84.61% | 9.41% | 79.89% |

The split-tail and masked versions were close in event time, but this protocol
did not preregister an equivalence margin; do not interpret their small
difference as proof of equivalence. NCU's higher occupancy or L2 throughput
also does not, by itself, identify the cause of end-to-end latency.

## Interpretation

The intervention failed its preregistered promotion threshold on the search
size and both held-out sizes. The split-tail version retained correctness but
did not improve the width-4 result or approach the scalar result. The measured
width-4 candidates were about 2.07–2.21x slower than scalar across these
sizes.

This falsifies the narrow claim that moving tail checks into a separate path
is sufficient to make this width-4 mapping faster on this workload/device. It
does not establish why width-4 is slow. Plausible remaining causes include
thread-level parallelism, instruction scheduling, launch/grid mapping, and
memory transaction behavior. NCU counters are observations, not unique causal
labels.

The research implication is specific: a profile can supply a useful,
testable hypothesis, but a structured interpretation is not validated until
its proposed intervention changes the measured outcome. This manually
designed intervention is a hardware-oracle control only; it does not show that
an LLM selected the hypothesis or learned from the result.

## Reproduction

```bash
python -m scripts.run_cuda_sass_hypothesis \
  benchmark_results/cuda-sass-hypothesis-new \
  --pairs 30 \
  --ncu /home/gbk/.cache/routeinfra/nsight-compute-2026.4/pkg/ncu
```

Primary artifacts:

- `experiment.json` — protocol, normalized receipts, result summary;
- `timings.csv` — every randomized paired timing sample;
- `ncu-*.csv` — raw NCU profiles;
- `sass_hypothesis.cu` and the three binaries — exact tested implementation.
