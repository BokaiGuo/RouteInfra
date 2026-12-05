# SGLang: continuation priority across the admission boundary

December 6, 2026. Follow-up to [resume priority](SGLANG_RESUME_PRIORITY_EXPERIMENT.md).
Fixed first-stage priority, 950 ms tool wait, 770 ms contender release, request
tokens and output lengths. Shifted only the background gate release (20 vs
650 ms after target completion) across the boundary, and compared resume
priority 0 vs 10 within each timing. Two fresh shape families, two repetitions
each, four arms per state. The engine was deterministic Triton BF16.

The client verifies which requests are streaming when the resume arrives:
the long decoder is active in both conditions, and either the contender
is already decoding or the gate is still decoding with the contender submitted
but not yet producing tokens. This is an observed admission-state proxy, not
a direct engine scheduler timestamp. Tool-end to first token includes client
submission lag, which was required to be at most 10 ms.

| Contender state at resume submission | Order flips | Release to first token saved | Full target path saved | Contender TTFT penalty | Batch completion penalty |
| --- | ---: | ---: | ---: | ---: | ---: |
| Already streaming | 0/4 | −0.20 ms | 6.68 ms | 0.65 ms | −1.29 ms |
| Still waiting | 4/4 | 1,531.68 ms | 1,532.16 ms | 245.84 ms | 0.12 ms |

Values are medians of differences within matched priority pairs. All 16 arms
passed the state checks and the prespecified SLO (batch completion ≤5,600 ms,
contender TTFT ≤2,500 ms). All 20 state/role groups agreed on token digests
across their four cells. There were 80 measured GPU requests and 21 focused
tests passed. This is a mechanism calibration, not a production-level latency
or net-benefit claim.

For A/B matching, tune neither arm using these test results: use a separate
calibration split and match baseline release-to-first-token distributions in a
region both mechanisms can reach. Record engine admission timing and actual
KV readback separately. The ~1.53 s intervention effect in this fixture is not
the same as a matched baseline symptom. C and the planner comparison were not run.

Reproduce with `scripts/run_sglang_resume_admission_boundary.py --model <snapshot>
--out-dir <fresh-dir>`. Protocol, receipts and summary are under
`benchmark_results/sglang-resume-admission-boundary-v1`.
