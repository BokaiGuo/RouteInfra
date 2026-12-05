# SGLang: admission priority and host KV residency

Mechanism calibration, December 6, 2026. The experiment isolates two interventions:
waiting-queue priority can matter only when requests compete for an admission slot;
increasing on-device KV residency should remove host reads, not merely change TTFT.
The two workloads are not yet symptom-matched. No planner LLM was called.

## Priority during decode

SGLang 0.5.3.post1, OLMo-2-0425-1B snapshot
`a1847dff35000b4271fa70afc5db10fd29fedbdf`, FP16, RTX 5060 Ti, CUDA Graph off.
In each paired trial, two active streaming decoders occupy both slots. After both
stream first-token events, a long competitor is sent; the short target is sent
25 ms later. Only target priority changes (0 vs 10), with FCFS for equal priorities
and preemption threshold 100,000. Prefix caching is off, and arm order alternates.
Prompt lengths are 384/576, with corresponding base decode lengths 128/160.
The rerun extends one active decoder by 64 tokens so only one slot frees first.

| Setup | Target TTFT paired savings, families 0/1 | Competitor TTFT paired penalty, families 0/1 | Cross-arm token sequence mismatches |
| --- | ---: | ---: | ---: |
| Same active decode length | −0.04 / +0.51 ms | — | 1/64 paired requests |
| Staggered active decode lengths | +506.39 / +522.05 ms | +24.44 / +24.18 ms | 6/64 paired requests |

All 32 paired scenarios across the two runs passed the client overlap check.
In the staggered run the target received a token before the queued competitor
in 16/16 elevated-priority arms vs 0/16 equal-priority arms. Median already-active
decode duration moved −3.14 and +7.25 ms (differences of arm medians by family).
The worst observed client stream gaps were 29.17 vs 29.04 ms and 38.85 vs
39.01 ms, respectively. Stream gaps are not a GPU ITL measurement or serving SLO.

Of the six staggered-run token mismatches, five involved the queued competitor
and one an already active decoder. The short target matched in all 16 pairs.
The scheduling mechanism is demonstrated, but the action is **not eligible**
under exact token parity; the mismatch is not attributed to a particular
kernel or floating-point reduction without a further experiment.

## Host KV readback

Two independent process blocks, with 4096→8192 and 8192→4096 pool order,
using fixed 2 GB host HiCache, 16-token pages, direct copies, write-through,
and unchanged prefill chunk size (2048). Each pool/block ran three repetitions
for each length. Serial cold and hot requests, two distinct pressure requests,
resume, and hot-after requests define disjoint client windows. Nsight CUDA
activity was audited for completed H→D copies of at least 4096 bytes; every
window contained GPU kernels (minimum 987), and every hot or hot-after
control had zero such copies. The generated token matched across pools for
all 72 paired request comparisons.

| Resume prompt | GPU pool 4096 | GPU pool 8192 | Resume TTFT median reduction by block |
| --- | ---: | ---: | ---: |
| 1536 tokens | 190 MiB in 6/6 | 0 in 6/6 | 1.59 / 1.64 ms |
| 1760 tokens | 218 MiB in 6/6 | 0 in 6/6 | 2.68 / 2.86 ms |

Copy durations summed to 8.29–8.36 ms and 9.66–9.74 ms, respectively; they
are not latency contributions, since work can overlap. TTFT was measured
with profiling enabled. These are not production performance receipts; this
experiment shows neither the net benefit of a larger pool under other workloads
nor the cost of reserving its additional memory.

## Decision and reproduction

Do not run Blind/Informed or match A/B just by scaling their TTFT. For A,
test whether a deterministic execution path preserves the admission effect
and token parity for *all* requests. Only then measure full-workflow benefit
under a shared SLO and align surface symptoms with B. For C, separately replay
a live keep-vs-resize cutover and charge admission pause, drain, replacement,
and first verified post-cutover resume. Measure the remaining-window benefit
in an independent trace; this pilot did not execute a cutover.

Run `scripts/run_sglang_priority_kv_mechanisms.py` with a local checkpoint,
fresh `--out-dir`, and `--experiment priority` (`--stagger 0` for the first
control), or `--experiment kv`, then `--experiment audit-kv` against its
output directory. Do not run arms concurrently on the same GPU. The runner
reuses the experimental CUDA memory capacity lookup to work around this
host's NVML driver/library mismatch; it does not modify the host.

Local artifacts under `benchmark_results/sglang-priority-kv-mechanisms-*`
include per-arm receipts, server logs, and the four raw Nsight captures.
256 priority and 144 KV requests passed prompt/completion length checks,
excluding warmups. Thirteen focused tests passed.
