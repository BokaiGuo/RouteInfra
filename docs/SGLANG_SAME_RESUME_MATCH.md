# SGLang calibration: same resume input, shorter contender

December 6, 2026. Follow-up to [the previous symptom calibration](SGLANG_RESUME_SYMPTOM_MATCH.md).
Holding the tokenized resume input fixed removes prompt length as an
alternative explanation. A primes the resume prefix on the GPU, resets the
cache between arms and changes only resume priority. Its queued contender
uses 16 input tokens and one output token (previously 192 and four). B uses
the same inputs and contrasts 4,096 vs. 8,192 device KV slots with host HiCache.
Both use BF16 OLMo-2 1B and FlashInfer. The frozen gate requires all three
mechanism pairs and a difference of at most 6 ms at every sorted baseline rank.

No cells passed. The 20-token short decoder left an admission slot too early;
the three sorted gaps for 1,760-token prompts were still 10.55–10.73 ms.
The 22-token arm changed first-token order in 6/6 pairs and reduced
release-to-first-token by 21.82–23.46 ms, but a slot was not demonstrably
occupied at client submission in both arms of any pair. Its baseline was
45.18–46.20 ms, versus B's 18.85–26.35 ms. These observations do not
establish a production-ready scheduling action.

B passed all six readback pairs: the smaller pool recorded 190 or 218 MiB
of large CUDA H→D copies per resume and 0.34–0.59 ms in the scheduler queue.
Larger-pool readback and both hot-control readbacks were zero at the same
copy threshold. Increasing the pool saved 1.32–7.94 ms in these paired
measurements. A's resume windows had no large H→D copies and all resume
outputs matched. In two A pairs, the longer background decoder produced
different output tokens across arms; those pairs remain in the audit.

The GPU run completed 192 generation requests excluding warmups, with
48 profiled request windows. All 13 SGLang-focused tests passed. No new
confirmation set, C cutover, or planner LLM ran. A useful independent next
step is to measure C's drain and verified recovery directly. A future
matched comparison needs a new intervention: e.g., vary B's actual
readback volume using identical larger prefixes on both sides, and require
explicit, engine-side confirmation of A's admission boundary.

Reproduce with `scripts/run_sglang_same_resume_match.py --model <snapshot>
--out-dir <fresh-dir>`. The frozen protocol, integrated timings, raw profiles
and gate results are under `benchmark_results/sglang-same-resume-match-v1`.
