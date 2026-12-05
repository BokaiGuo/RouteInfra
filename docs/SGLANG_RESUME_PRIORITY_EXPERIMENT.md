# SGLang: when priority helps a resumed request

Follow-up to [the continuation confirmation](SGLANG_PRIORITY_WORKFLOW_CONFIRMATION.md).
In its failed pair, priority brought the first token forward by 951 ms, but
the continuation's TTFT rose from 52 to 1,063 ms. Decode duration stayed
near 304 ms. The queued background request had already emitted its first
token before the continuation was submitted. This locates most of the loss
before the first continuation token, but does not establish exact server
queue time.

The new experiment fixes first-stage priority at 10. It releases the
continuation 70 ms after observing the first token of the background
request (and after target completion), so two streaming decoders are active.
Within each pressure condition, the only configuration change is continuation
priority 0 vs 10. The pressure condition adds one earlier queued competitor;
the negative control has none. This measures queue reordering without
preemption, in deterministic Triton BF16, on two fresh shape families.
Three repeats per family ran in one serving process.

| Earlier queued competitor | Resume gains admission order | Resume TTFT saved | Target path saved | Batch completion penalty |
| --- | ---: | ---: | ---: | ---: |
| No | Not applicable | −0.90 ms | −1.01 ms | −0.34 ms |
| Yes | 6/6 | 128.34 ms | 93.63 ms | 90.75 ms |

All values are medians of paired changes. In the pressure arm, the earlier
competitor's TTFT rose by a paired median of 114.88 ms. All 24 replay arms
passed the fixed SLOs (batch completion 4,000 ms; background and competitor
TTFT 1,800 ms where applicable), all passed client overlap checks, and all
66 same-input cross-priority token comparisons matched. The 132 measured
requests exclude warmups. Nineteen focused regression tests passed.

Continuation priority helps when it can change who gets the next slot; it
does not itself free an occupied slot. The negative control shows no material
effect in this pilot, not a statistical equivalence guarantee. A/B should
match post-tool release-to-first-token delay while separately recording
admission and actual KV readback; a future experiment can hold priority
fixed and move the release across a controlled admission boundary, without
changing the tool delay in the claimed objective. This run neither executed
the KV cutover C nor called a planner model.

Reproduce with `scripts/run_sglang_resume_priority.py --model <snapshot>
--out-dir <fresh-dir>`. Protocol, raw receipts, and summary are in
`benchmark_results/sglang-resume-priority-v1`.
