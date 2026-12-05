# Fixed-input causal attention: backend ranking depends on execution mode

The [40 ms discovery experiment](CUDA_ATTENTION_FIRST_PROFIT_EXPERIMENT.md)
observed five losing switches after confirmation. Its phases changed
input seeds and execution order together. This mechanism replay asks
whether the reversals persist when measured under one fixed execution mode,
and whether deliberately changing the execution mode can reverse the winner.
It does not evaluate or tune a ranking policy.

## Frozen protocol

Five lengths (307, 365, 423, 1021, 2101), one SHA-256-verified Q/K/V per
length across three fresh processes, and randomized length/process order.
For each process, eager and CUDA Graph are interleaved over six rounds.
Within a round and mode, confirmation and audit blocks alternate their order;
each block exactly balances cuDNN-first and Flash-first pairs. Every recorded
sample times 20 SDPA calls and checks the last output against the same
explicit FP32 reference using 0.003 absolute and relative tolerances.
Classify the median paired latency gap as a win only when it exceeds the
larger of 0.25 µs or 3% of that block's cuDNN median. This is a practical
margin, not a statistical confidence bound. Confirm/audit blocks are disjoint
measurements in the same process, not independent machines or workload draws.

Eager times a host-fed loop of PyTorch calls; graph times one captured batch
of 20 calls. They are two operational modes, not a controlled decomposition
of CPU overhead. GPU SM and memory clocks, temperature, and P-state are
sampled at block boundaries. Isolated Nsight Systems capture is separate
from timing. PyTorch's embedded profiler failed with
`CUPTI_ERROR_INVALID_DEVICE` in a preliminary run; that run is not used.

## Measured outcome

| Sequence length | Eager median µs (cuDNN / Flash) | Graph median µs (cuDNN / Flash) |
| ---: | ---: | ---: |
| 307 | 31.61 / **27.77** | **10.45** / 13.11 |
| 365 | 32.11 / **28.23** | **12.39** / 13.31 |
| 423 | 32.37 / **28.29** | **14.14** / 16.49 |
| 1021 | 55.40 / 55.30 | 55.25 / 55.18 |
| 2101 | 160.14 / 162.02 | 159.83 / 161.97 |

Bold marks the direction supported by the paired margin. Eager: 54/90
Flash-to-Flash, 36/90 tie-to-tie; graph: 54/90 cuDNN-to-cuDNN, 36/90
tie-to-tie. No confirmation-to-audit flips in either mode. Grouping by
which backend runs first leaves the short-length direction unchanged.
All 20 isolated Nsight traces captured GPU kernels: one launch in each
eager capture and 20 in each graph capture. For each of the ten
length/backend combinations, the named kernel matched across modes.
At length 307, the isolated eager kernel activity took 11.62 µs for
cuDNN and 15.17 µs for Flash, the opposite ordering of the host-fed
20-call eager timing. These captures do not decompose launch gaps
from other effects or explain the earlier run's reversals.

All 720 clock snapshots report P1 and 13,801 MHz memory; SM ranges from
2,565 to 2,805 MHz and temperature from 35 to 55 °C. These are boundary
snapshots, not per-kernel measurements or a clock intervention.
All 2,880 timing samples passed the FP32 reference check. CUDA-focused
tests: 114 passed.

**Routing implication:** keep eager and graph receipts separate; compare
backends in the actual mode of deployment. Next, use independent calibration
to preselect fresh queues with at least two admissible backend switches in
the same mode. Treat graph capture/setup separately from resident replay
cost. A nominally different ordering cannot be tested if the common
admission gate leaves just one option.

## Reproduction

```bash
out=benchmark_results/cuda-attention-stability-rerun
python scripts/run_cuda_attention_stability.py --output "$out"
nsys profile --trace=cuda --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  --cuda-graph-trace=node -o "$out/trace-307-graph-cudnn" \
  python scripts/run_cuda_attention_stability.py --output "$out/unused.json" \
  --child 307 0 --trace graph cudnn
nsys stats --report cuda_gpu_kern_sum --format csv --output . \
  "$out/trace-307-graph-cudnn.nsys-rep"
```

The dated run is in `benchmark_results/cuda-attention-stability-20261204-main`.
Per-process JSON contains all sample latencies, the input digest, and clocks;
Nsight reports and kernel CSVs are separate artifacts.
