# SGLang A/B resume symptom calibration

December 6, 2026. Follow-up to [the continuation admission boundary](SGLANG_RESUME_ADMISSION_BOUNDARY.md).
Use the same client metric in both workloads: estimated tool end (the scheduled
release after a 160 ms wait) to first generated token. Join the SGLang timing
log by request ID to measure wait-queue entry to first-forward admission, and
audit completed CUDA H→D copies ≥4096 bytes in each measured request window.
The two workloads use the same OLMo checkpoint, BF16 and FlashInfer; they
do not share identical prompt lengths or cache settings. These are synthetic
calibration profiles, not serving tail estimates.

Before collection the protocol fixed three trials per configuration and a
maximum 6 ms difference at every rank between the three sorted *baseline*
latencies. All three pairs also had to pass the mechanism gates on each side.

| Baseline | Release to first token range | Scheduler queue range | H→D per resume |
| --- | ---: | ---: | ---: |
| A, waiting candidate, 23/26/29 initial decode tokens | 86.37–134.67 ms | 59.93–107.96 ms | 0 |
| B, 1,536/1,760 prompt tokens, 4,096 KV slots | 18.22–26.01 ms | 0.28–0.51 ms | 190/218 MiB |

A passed 9/9 mechanism pairs: elevated priority reversed the first-token
order against its contender, improved timing by about 52–54 ms, and had
no large H→D copies. B passed 6/6 mechanism pairs: 8,192 slots removed all
observed large readback, including zero on the hot controls across both
pools. All profiled windows contained GPU kernels. Every resume token
matched its comparison arm. This run did not validate the output sequences
of the background A decoders across arms.

No configuration pair qualified: even the smallest observed A baseline and
largest B baseline differ by 60.37 ms. This rejects the sampled grid, not all
possible settings. The A sweep mainly shifted the running decoder's residual
time while leaving the roughly 53 ms priority contrast almost fixed; simply
tuning that residual cannot remove the contender's cost. For a new calibration,
reduce the contender's prefill/output work and use the same resume prompt on
both sides; keep the schedule and readback checks, and use an independent
confirmation set only once a match is frozen. If this still has no overlap,
report that these fixtures cannot support the desired comparison.

Reproduce with `scripts/run_sglang_symptom_match.py --model <snapshot>
--out-dir <fresh-dir>`. Raw profiles, engine logs, protocol and integrated
results are under `benchmark_results/sglang-symptom-match-v1`. The run
completed 144 GPU requests excluding warmups, with 42 profiled request
windows joined to engine timing. 23 targeted tests passed. No C cutover or
planner model call was made.
