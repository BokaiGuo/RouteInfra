# FreeInference capacity-model replay and SGLang validation gate

## Question and boundary

This follow-up asks whether the public FreeInference request chronology and
16-token prefix identities produce materially different *modeled* continuation
misses under explicit capacity and replacement assumptions. It is a workload
screen, not evidence that a serving engine had a hit, eviction, transfer, or
latency outcome.

The upstream data is pinned to
`harvardMadsys/freeinference_agentic_trace` revision
`8e19f778bea4574b727df4f3b6f3faf598fa3dd4` (CC BY 4.0). Five non-contiguous
release weeks were audited: May 17, May 24, May 31, June 7, and July 5, 2026.
Raw prompts are not released. The audit uses week-local block identities and
recorded request start/end times only.

The local engine is SGLang `0.5.3.post1`. Its actual cache is a radix tree:
eviction chooses eligible leaves, LRU ranks by node `last_access_time`, LFU
ranks by `(hit_count, last_access_time)`, and request matching holds ancestor
nodes through `lock_ref`. HiRadixCache also has host-residency and asynchronous
backup/load state. The public trace does not expose SGLang admission times,
radix-node segmentation, in-flight lock references, or cache-residency events.
Consequently, neither model below is described as a faithful SGLang simulator.

## Model contract

`scripts/replay_freeinference_flat_lru.py` runs two block-level sensitivity
models (`flat-block-lru` and `flat-block-lfu`) at 4,096, 8,192, and 16,384
token capacities. It:

- admits only requests at or below a declared 4,096-token context limit;
- keeps every eligible request, but isolates cache namespaces by account,
  model, and provider; labels and identifiers are not emitted;
- orders recorded request starts and completions, processing completions first
  at tied timestamps;
- looks up and touches the longest resident leading block prefix at request
  start, pins those resident blocks until recorded request completion, and
  inserts every prompt block at completion;
- gives newly computed blocks no in-flight pin and assumes no separate host
  tier, radix-tree leaf grouping, or write-through behavior;
- reports tool-triggered shared-prefix candidates, modeled hits/misses, and
  root-workflow clusters affected by a modeled miss.

The block-LFU policy is deliberately only an approximation: it increments a
flat block frequency when that block is hit. SGLang increments radix-node
`hit_count`; those are not equivalent because the trace does not include the
engine's node boundaries.

## Five-week observed trace audit

The timeline audit is in
`benchmark_results/freeinference-prefix-timeline-v1/five-week-cohort.json`.
Its root-workflow bootstrap unit is preserved; request rows inside one
workflow are not treated as independent samples.

| Week starting | Root workflows | Tool transitions | Tool gap median | Tool gap <=1 s | Median shared prefix | Next-prompt prefix-token coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| May 17 | 106 | 9,953 | 3.409 s | 24.3% | 87,568 tokens | 90.9% |
| May 24 | 135 | 11,859 | 1.205 s | 45.1% | 96,192 tokens | 96.9% |
| May 31 | 65 | 6,828 | 1.637 s | 26.9% | 101,776 tokens | 98.7% |
| June 7 | 80 | 6,422 | 1.057 s | 48.3% | 100,776 tokens | 99.0% |
| July 5 | 832 | 64,149 | 1.417 s | 39.8% | 62,096 tokens | 98.3% |

The five weeks contain 104,050 requests and 1,218 root-workflow clusters.
Tool continuations have substantial shared-prefix opportunity in every week,
but the observed <=1-second share varies from 24.3% to 48.3%. Thus high prefix
overlap does not justify one universal short retention horizon.

July includes one overlapping adjacent user-triggered request interval. The
audit preserves signed `next.start - previous.end`, reports overlaps
separately, and does not count a negative interval as a zero-wait event. The
other four weeks have no such overlap.

## Model-only capacity result

The machine receipt is
`benchmark_results/freeinference-prefix-timeline-v1/block-replacement-five-week.json`.
Only 4,096-token-and-shorter requests are in the model. This yields 16, 4, 26,
2, and 744 requests in the five weeks respectively; the first four weeks are
too sparse at this local context limit to support useful capacity claims.
July's 744 requests cover 228 root workflows and 57,684 tool-transition
candidate shared-prefix blocks.

For the July subset:

| Modeled replacement | Capacity | Tool candidate blocks | Modeled shared-prefix hits | Workflows with any modeled tool miss |
| --- | ---: | ---: | ---: | ---: |
| flat-block-LRU | 4,096 tokens | 57,684 | 57,570 | 1 / 228 |
| flat-block-LRU | 8,192 tokens | 57,684 | 57,684 | 0 / 228 |
| flat-block-LFU | 4,096 tokens | 57,684 | 844 | 227 / 228 |
| flat-block-LFU | 8,192 tokens | 57,684 | 1,922 | 225 / 228 |
| flat-block-LFU | 16,384 tokens | 57,684 | 4,671 | 221 / 228 |

The large LRU/LFU disagreement is evidence that the answer is sensitive to
replacement semantics in this *model*, not evidence that LRU is better in
SGLang. In particular, flat-block LFU can evict newly inserted zero-frequency
blocks aggressively, while SGLang LFU operates on radix nodes and updates
frequency according to its own request/cache path. This disagreement is a
useful falsification target for live validation.

## SGLang live validation status

PyTorch CUDA allocation works on the local RTX 5060 Ti, although `nvidia-smi`
cannot initialize NVML (`Driver/library version mismatch`,
`NVML library version: 595.112`). A small live SGLang `0.5.3.post1` witness was
run with the local OLMo-2-1B checkpoint, a 512-token pool, and isolated LRU
and LFU processes. In each process, a repeated 224-token synthetic prompt
reported 208 cached tokens. After two distinct prompts created cache pressure,
the later A and B probes both reported zero cached tokens under both policies.
Output digests matched across policies.

This confirms the local request-level cache-hit observation path and a
post-pressure loss of the tested prefixes. It does **not** validate the public
trace's capacity prediction: the witness is a tiny synthetic workload, does
not count internal radix-leaf eviction events, and does not measure H2D
transfers. It also failed to reproduce the model's LRU/LFU policy separation.
That mismatch is a negative result for the current flat-block model, not a
reason to tune it on this witness and call it confirmed. The generated receipt
is `benchmark_results/freeinference-prefix-timeline-v1/sglang-policy-witness.json`;
the reproducible runner is `scripts/validate_sglang_cache_policy_witness.py`.

The next live test should use a small,
deterministically synthesized token trace that preserves only the selected
workflow prefix-equality graph, with a one-to-one synthetic token-block mapping
and explicit account/model/provider namespaces. This avoids claiming access to
or reconstructing original prompt contents. Run the same sequence in isolated
processes with SGLang LRU and LFU, fixed KV capacity and arrival schedule.
Record:

1. per-request `meta_info.cached_tokens` and expected shared-prefix blocks;
2. instrumented SGLang radix-leaf eviction count/tokens and victim-policy
   priorities;
3. CUDA activity and H2D bytes where hierarchical cache readback is enabled;
4. token/output parity, context compliance, and request-event timing error.

Only agreement between the predeclared model prediction and those engine
receipts can qualify a trace family for a larger live experiment. The current
tiny witness shows why internal eviction counts and a trace-derived prefix
graph are needed: simple request-level hit observations do not explain which
radix leaves were removed. A mismatch is retained as model error; do not retune
the model on the same held-out family and report it as confirmation.

## Reproduction

Download selected weeks' Parquet tables using the upstream release downloader,
then run:

```bash
python scripts/audit_freeinference_prefix_timeline.py \
  --release-dir /path/to/freeinference/release \
  --week 2026-05-17_2026-05-23 \
  --week 2026-05-24_2026-05-30 \
  --week 2026-05-31_2026-06-06 \
  --week 2026-06-07_2026-06-13 \
  --week 2026-07-05_2026-07-11 \
  --source-revision 8e19f778bea4574b727df4f3b6f3faf598fa3dd4 \
  --output five-week-cohort.json

python scripts/replay_freeinference_flat_lru.py \
  --release-dir /path/to/freeinference/release \
  --week 2026-05-17_2026-05-23 \
  --week 2026-05-24_2026-05-30 \
  --week 2026-05-31_2026-06-06 \
  --week 2026-06-07_2026-06-13 \
  --week 2026-07-05_2026-07-11 \
  --source-revision 8e19f778bea4574b727df4f3b6f3faf598fa3dd4 \
  --capacity-tokens 4096 \
  --capacity-tokens 8192 \
  --capacity-tokens 16384 \
  --max-prompt-tokens 4096 \
  --output capacity-replay.json
```

All reported replay values are model-derived counts. No latency, cache
profitability, production threshold, or LLM feedback benefit is inferred.
