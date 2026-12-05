# SGLang priority: replay repeatability before accepting a scheduling action

December 6, 2026. Follow-up to [admission priority and KV residency](SGLANG_PRIORITY_KV_MECHANISMS.md).
The action needs both a change in admission order and exact output parity for
all roles. A shorter target TTFT alone cannot establish either correctness or a
whole-workflow win.

Replay four prior inputs per family (indices 0, 1, 6, 7), using the same model
snapshot, two occupied slots, 64-token offset between the active decoders, and
disabled radix cache / CUDA Graph. Replay equal and elevated priority twice
per state, alternating `0,10,10,0` and `10,0,0,10`. A disagreement between
same-priority repeats is distinguished from `A,A` versus `B,B`, which is
stable within each arm but associated with the change in scheduling policy.
These eight old inputs are diagnostic cases, not an independent test set.

## Default FP16 path

All 32 replays overlapped two active decoders, and in all eight states the
target moved ahead of the queued competitor in both elevated-priority replays.
Family medians of target TTFT savings were 507.46 and 521.71 ms. All target
outputs agreed; two already active request-role cases had same-policy
disagreement at elevated priority, and the queued competitor had three
`A,A` versus `B,B` disagreements. These observations separate repeat noise
from policy-associated divergence but do not localize a CUDA kernel or prove
a specific numerical mechanism.

## Deterministic paths

FP16 with deterministic inference failed during warm-up with both Triton and
FlashInfer attention. Both logs identify the same batch-invariant linear
kernel: its 115,200-byte shared-memory requirement exceeded the 101,376-byte
limit. That is a runtime availability failure, not a failed parity comparison.
The first BF16 FlashInfer attempt timed out during warm-up at the old 22.5 s
readiness limit; its cause was not established. BF16 is a separate arithmetic
contract and does not repair or validate the FP16 deployment.

Deterministic Triton BF16 completed all 32 replays with valid overlap and the
intended order in all eight states. All 32 state/role cases had identical
token digests over their four replays. Family medians of paired target savings
were 865.57 and 893.63 ms; median competitor penalties were 40.44 and 40.28 ms.
The larger within-mode effect is not a speedup over FP16: absolute
elevated-priority target TTFT increased from 953/1214 ms with default FP16 to
1685/2132 ms with deterministic Triton BF16. Backend, precision, and deterministic
execution all changed, so this cross-mode difference has no single-factor attribution.

## Reproduction and follow-up

Run `scripts/run_sglang_priority_parity.py --model <snapshot> --out-dir <new-dir>
--mode <mode>`. Local results are under `benchmark_results/sglang-priority-parity-*`;
the per-state output digests and time stamps are in `replays.json`, while server
logs and launch arguments preserve failed configurations. The admission rule
and stream parser are shared with the previous experiment.

Do not align A/B symptoms until an action passes parity again on independent
families and still benefits the target under a whole-workflow SLO. No LLM
comparison or C cutover occurred in this replay. C needs a separate measured
replacement: pause admission, drain, replace the engine, verify a real resume,
then score the remaining horizon against keep, charging all transitions.
