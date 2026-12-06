# A: bounded continuation admission reservation

The preceding crossover showed that scheduler queue relief need not translate
into workflow savings. This test reserves one opportunity for a known
continuation by briefly holding a single background arrival at the client.
The hold ends at the continuation's first token or 150 ms after the
first-stage completion, whichever comes first. The background arrival is
scheduled at 60 ms and the continuation at 130 ms. Its added wait is counted
from the original arrival, even before HTTP submission. This is not an engine
slot reservation and it changes neither KV allocation nor server priority.

The foreground metric spans the first-stage submission, tool wait, resume
decode, and final dependent generation. Background constraints are checked
separately from foreground gain. `keep` and `repeat_keep` give a same-policy
drift reference in each trial; their order alternates around `reserve`, which
is always in the middle. The same deterministic BF16 Triton process handles
all arms, with prefix reuse off. This is a mechanism calibration, not an
independent process confirmation or a production SLO estimate.

## Observed result

Two families × four trials × three arms completed 24 workflows and 120
requests, excluding warmup. All role-wise token outputs matched across arms.
The reservation shortened tool-release-to-resume-first-token latency by
804–1,052 ms, but increased final-request TTFT by 873–1,120 ms. Across all
pairs the foreground workflow took longer; median regressions were
64.94 ms and 66.82 ms by family. Absolute SLO checks passed, but maximum
background TTFT increases of 248.92 and 336.46 ms exceeded the frozen 220 ms
margin; its completion latency also exceeded the relative cap in both
families. The longer family additionally failed its required client-side
contention predicate in six incumbent/repeat cells. These cells stay in the
audit; the shorter family passed the predicate in every arm and still
showed a regression. Neither family qualified.

The data do not support using single-admission reservation as A's intervention.
A prospective follow-up can compare bounded chain-level admission with a
single-stage reservation, but should keep the same background accounting
and include a no-contender control. If chain protection cannot satisfy both
foreground and background bounds, use an intervention that reduces service
demand or interference without serially postponing the same background job.

```sh
PYTHONPATH=. python scripts/run_sglang_stage2_resume_reservation.py \
  --model <local-model-snapshot> --out-dir <fresh-output-directory>
```

Run receipts: `benchmark_results/sglang-stage2-reserve-v1/` (`protocol.json`,
`pairs.json`, `errors.json`, and `summary.json`). No planner calls or A/B
matching were run.
