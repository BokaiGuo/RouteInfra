# Symbolic + Hardware Oracle Affine Tiling Pilot

## Result

On December 3, 2026, RouteInfra ran a schedule-coupled experiment through its
local evaluation funnel: build, differential correctness, restricted affine
RAW-dependence proof, paired CPU timing, and held-out integration checks.
The exact run and immutable SQLite receipts are in
`benchmark_results/dual-oracle-affine-20261203-v3/`.

The benchmark is an in-place shifted copy:

```text
for i in [0, 256):
  for j in [1, 256):
    A[i + 1, j - 1] = A[i, j]
```

The candidate schedule tuple is used by the deterministic C renderer and the
affine dependence obligation generator. The sandboxed build checks the
candidate C and MLIR hashes against the candidate's schedule manifest. The
formal result is specifically about whether the declared lexicographic tiled
schedule reverses a RAW dependence in this restricted affine model. It is not
a proof that arbitrary C source is equivalent to MLIR or to the baseline.

| Candidate | Build / correctness / symbolic / integration | Median speedup | 95% paired-bootstrap interval |
| --- | --- | ---: | ---: |
| Baseline reference | Pass | 1.000× | Reference |
| Tile 1×1 | Pass; Z3 `unsat` for reversed RAW dependence | 0.293× | 0.293–0.294× |
| Tile 1×8 | Pass; Z3 `unsat` for reversed RAW dependence | 0.516× | 0.514–0.517× |
| Tile 1×32 | Pass; Z3 `unsat` for reversed RAW dependence | 0.999× | 0.999–1.001× |
| Tile 2×8 | Build pass; differential correctness fail | Not measured | Not applicable |

Each measured candidate used 20 balanced, seeded baseline/candidate pairs.
Each native benchmark process reset the same 256×256 input and ran the kernel
512 times; the harness measured paired process wall time. GCC used
`-std=c11 -O3 -march=native` on an Intel Core i5-14600K, pinned to CPU 2.
The measured quantity includes process and sandbox overhead, so it is not
kernel-only latency or a hardware-counter profile.

The primary observation is negative but useful: legality did not imply a
performance win. Small tiles were substantially slower, while 1×32 was
indistinguishable from the baseline at this workload. The 2×8 candidate was
rejected by differential correctness before the funnel ran its symbolic
stage; it has no formal or hardware result in the evaluation receipt.

## Evidence and Reproduction

The v3 protocol digest is
`sha256:e116dc97b2fc85101debfed050ee6ace81981747fa2c6706df9d88d08a883802`.
The three proof-scope digests and per-pair timing samples are in
`receipts.sqlite3`; `summary.json` is a compact readout. The earlier v1
process-launch pilot is preserved separately but is not used for the table
above because Python/subprocess startup dominated the small kernel. The v2
run used the native repeated-kernel driver and was a protocol calibration;
v3 is the recorded result.

Reproduce from the repository root on a Linux host with GCC, bubblewrap,
MLIR 20, and the configured Z3 Python environment:

```bash
taskset -c 2 python -m scripts.run_symbolic_dual_oracle_affine \
  benchmark_results/dual-oracle-affine-$(date +%Y%m%d-%H%M%S)
```

The output path must not already exist. The command uses 20 paired samples by
default and stores the exact candidate trees, oracle inputs, protocol manifest,
summary, and append-only receipts. A repeat on a different machine or compiler
is a new experiment, not a continuation of this run.

## Claim Boundary

- This pilot demonstrates the local dual-oracle execution path on one
  hand-authored affine dependence kernel and a deterministic schedule sweep.
- It does not test an LLM, ReAct, dynamic scope, search, or test-time scaling.
- The affine frontend accepts only its documented restricted grammar and
  checks RAW dependence legality, not all memory dependences or whole-program
  equivalence.
- The proof input and C candidate share a trusted generator/schedule tuple;
  the proof does not independently establish correctness of that generator.
- The hardware oracle is CPU process wall time. No Nsight, `perf` counters,
  GPU kernel, or general profiler diagnosis was collected.
- The measured result is a pilot on one CPU, one compiler, one fixed workload,
  and one run. It supports no general claim about tiling or RouteInfra search.
