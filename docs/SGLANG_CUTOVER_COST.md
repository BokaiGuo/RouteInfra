# SGLang C calibration: drain and replace one replica

December 6, 2026. Independent of the [A/B matching gate](SGLANG_SAME_RESUME_MATCH.md).
This experiment measured the real cost of increasing the startup-only device
KV slot budget from 4,096 to 8,192 on the same local GPU, using BF16 OLMo-2 1B
and FlashInfer. The harness was the sole client. From a live decoding request,
it stopped submitting, let that request finish, stopped the incumbent, launched
the replacement, and verified the replacement's output tokens against a canary
from the incumbent before reopening. This was not a live migration or a
production ingress test; there was no spare replica.

The locked protocol uses four matched workflows per family and charges the
one-off cutover once. The full workflow includes the initial request, ordered
cache-pressure requests, the tool-wait dependency and the resume. The
point counterfactual is `N × median(paired workflow savings) − cutover`.
Both arms must pass the same gates: resume first token ≤100 ms from the
scheduled tool end, full workflow ≤1,000 ms, and exact generated-token parity.
The 8- and 256-workflow horizons are projections, not runs of that length.
No probe or planner was billed because none ran.

| Input tokens | Cutover | Median paired workflow savings | Net at 8 workflows | Net at 256 workflows |
| ---: | ---: | ---: | ---: | ---: |
| 1,568 | 15.17 s | 1.40 ms | −15.16 s | −14.81 s |
| 1,696 | 15.22 s | 1.61 ms | −15.21 s | −14.81 s |
| 1,856 | 14.77 s | 3.26 ms | Not scored | Not scored |

At 1,856 tokens the incumbent exceeded the resume SLO (maximum 104.70 ms)
while the replacement stayed within it (99.49 ms); this is not a comparison
between two compliant options. All 12 measured workflow pairs had exact
output-token parity across their four requests, and all three canaries matched.
The replacement's launch-to-ready took 12.24–12.50 s; drain took about 0.445 s,
incumbent teardown 2.02–2.22 s, and canary verification 0.058–0.066 s.

This is a calibration pilot for C, not confirmation that its ~1.4–1.6 ms
steady-state benefit generalizes. The incumbent always ran first, there was no
keep/keep noise control, and the workflow run did not instrument CUDA copies.
Next, run independent families with counterbalanced pre/post order for the
steady-state comparison and a same-configuration negative control. Keep the
actual forward cutover measurement separate; if the steady-state gain stands
above the noise floor, C offers a clean distinction between compliance and
economic value.

Reproduce with `scripts/run_sglang_cutover_cost.py --model <local-snapshot>
--out-dir <fresh-dir>`. The run completed 129 generation requests excluding
server warmups (including harness warm-ups); 15 SGLang-targeted tests passed.
Raw timestamps, gate results and commands are in
`benchmark_results/sglang-cutover-cost-v1`.
