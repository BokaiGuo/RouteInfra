# SGLang priority: fresh continuation-trace confirmation

December 6, 2026. Follow-up to [priority parity replay](SGLANG_PRIORITY_PARITY_REPLAY.md).
This experiment tests whether earlier admission survives an actual dependent
generation and still satisfies the batch and competitor timing constraints.

Freeze deterministic Triton BF16, the same OLMo snapshot and single GPU,
and switch only the target path's priority (0 vs 10, including its second stage).
The target finishes before a fixed 20/50/80 ms delay and a second request.
This is a synthetic tool-wait dependency with fixed continuation input; it
does not execute a tool, reuse KV, or represent a production workflow trace.
Three new shape families, two repeats in each of two fresh serving processes,
with alternating presentation order. Before collection, lock: valid queue
overlap and changed order, exact token agreement in all five roles, at least
50 ms TTFT improvement, positive target-path completion savings, and both
arms meeting batch completion ≤4,000 ms and competitor TTFT ≤1,800 ms.

| Prompt tokens | Joint passes | Target TTFT saved | Target path saved | Competitor TTFT penalty | Batch completion penalty |
| --- | ---: | ---: | ---: | ---: | ---: |
| 272 | 4/4 | 652.18 ms | 54.01 ms | 37.90 ms | 23.73 ms |
| 448 | 4/4 | 771.75 ms | 79.23 ms | 38.96 ms | 24.34 ms |
| 704 | 3/4 | 1112.82 ms | 103.87 ms | 38.93 ms | 27.21 ms |

Values are medians of paired differences. All 24 workflow arms met both
SLOs and all 60 request-level token comparisons matched. In block 0, family
704, repeat 0, target TTFT fell by 951.18 ms but the complete target path
took 60.33 ms longer, so the pair failed. The result supports admission
priority as a candidate for improving the target's latency, not superior
batch throughput or aggregate utility. It does not establish why the
dependent request waited; the next controlled intervention can hold the
first-stage action constant and vary the second-stage release or admission
separately. Align A/B on the same user-visible stage metric only after
locking that trace and cost objective.

Run `scripts/run_sglang_priority_workflow.py --model <snapshot> --out-dir <fresh-dir>`.
The run artifacts in `benchmark_results/sglang-priority-workflow-v1` include
the preregistered protocol, two process logs, per-pair receipts, and the summary.
120 measured GPU requests completed; 17 focused regression tests passed.
No C cutover or planner LLM comparison ran in this round. C still needs a
separate keep-vs-replace trial with measured drain and verified resume.
