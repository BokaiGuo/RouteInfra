# RouteInfra v4.0: Stage 2 experiment harness

The Stage 2 harness and classical baselines are research code. They do not
drive production scheduling. See the
[serving value-of-information protocol](SERVING_VALUE_OF_INFORMATION_WHITEPAPER.md)
for the workload motivation.

## Running a decision point

1. Freeze a `Parent` with config, workload, warmup and independently observed
   state digests. Reuse `serving_forks.process_factory` to launch isolated
   engines; its reconstruction callback must warm the engine and independently
   attest the observed state. The digests do not by themselves prove that all
   cache or scheduler state is equivalent. If reconstruction cannot distinguish
   the state of interest, do not use the resulting fork as a causal pair.
2. Supply aggregate counters as `probe_0`. Register paid `Probe` callbacks as
   `Probe_1` (phase split) and `Probe_2` (microarchitecture/cache dynamics).
   Callbacks return finite numeric diagnostics from the supplied fork. Do not
   replace missing engine counters with zero. Probe price, including what is
   charged on failure, is frozen before replay; actual wall time is logged
   separately. Bound fork startup, warmup, collection and teardown together.
3. Apply matching `MemoryBound` envelopes to candidate actions and, if they
   allocate resources, paid probes. The bound reserves resident and workspace
   bytes and rounds *each* active sequence up to its KV block count. It
   excludes configurations outside this reservation envelope, not all possible
   OOMs. The replay judge independently checks output correctness, the frozen
   SLO and measured peak memory.
4. Score against an independent confirmation table keyed by action. Assemble
   `ActionEvidence` with `confirmation_evidence`, passing complete paired
   workflow times and off-path costs in utility-seconds. The harness never
   includes this table in a policy `View`. Each action entry should use the
   same held-out workflow set and comparison horizon. Compare against the
   parent including any on-path cutover stall in the child's workflow latency.

`track1(policy, informed_first=...)` buys one shared `Probe_1` on a fresh fork,
charges both arms the same price, and calls the same stateless policy once per
arm. The blind arm receives an executed-but-hidden marker, never the value or
error details. Keep the policy version, sampling configuration and prompt
token budget matched at the caller. A failed probe stays in the audit and must
not be counted as successfully delivered information. Before using live LLM
calls, freeze arm order by trace family and log provider token usage.

`track2(policy)` starts a separate equal wall-clock budget for each contender.
It offers only probes that have not already been bought and for which a
terminal decision slot remains. It logs the decision path, paid probes,
failures, chosen action and accepted action. A policy can always stop with
`Decision("action", "keep", 0)`. The wall cap is a cooperative asyncio
deadline, not hard process preemption; transport and engine callbacks must
release resources on cancellation, and wall overruns must be audited.

## Baselines and calibration

- `RuleTree`: derive candidate scores from approved observations and a
  calibration-only projection of `remaining_workflows × savings − transition`.
  Take a clear diagnostic branch only if the corresponding action could pay
  back. Under ambiguity, compare the capped values of all available probes
  after price; hold if no option has positive value. Freeze the threshold,
  margin and probe values before evaluating holdout.
- `StateAwareLinUCB`: one weighted ridge model per action/probe arm. Features
  include workload state, remaining budget, aggregate counters, paid results
  and missingness. Supply the non-LLM baseline structured DAG facts (e.g.,
  remaining stages) when they are supplied to the LLM. Normalize and fit on
  calibration families only, with equal total family weight. Require multiple
  distinct families per arm. Evaluation is frozen, not online learning.
  Choose the highest positive upper-confidence value, else hold. For a
  deployment action, label with independent net utility including physical
  transition. For a probe, label with continuation utility from a frozen
  calibration policy including downstream purchases, excluding the current
  probe's fee (the policy subtracts the actual menu price once at selection).
  Do not train from holdout outcomes or assign unobserved arms a zero label.
  Freeze feature keys, `alpha`, ridge and family support; `alpha=0` gives a
  useful greedy control. Compare both rules and the bandit; report their
  outcomes individually rather than choosing a best baseline on holdout.

## Accounting and interpretation

Net gain is the sum of paired parent-minus-child workflow latency, minus
off-path transition costs, paid probes and measured policy time converted at a
frozen rate. Do not add an extra transition fee for a stall already inside the
timed replay. A gate failure keeps the parent but does not refund information
or decision costs; if live confirmation itself incurs a cost, meter it as a
paid attempt, regardless of whether deployment follows. An offline hindsight
table for scoring every arm is experimental measurement overhead, not a
per-policy purchase. The oracle skips information costs but pays physical
transition costs. Its menu includes hold. NDE is null when the oracle cannot
beat hold; keep those tasks in absolute net gain and regret. Compare arms or
build confidence intervals by whole trace family, not request.

The contract tests use synthetic fixtures to verify cost and isolation, not to
validate state aliases or claim serving speedups:

```sh
python -m pytest -q tests/test_serving_stage2.py tests/test_serving_forks.py \
    tests/test_serving_decision_efficiency.py tests/test_token_serving_replay.py
```

A live experiment still needs engine-specific `Probe_1/2` evidence, distinct
trace families for fitting and scoring, and independent evidence for symptom
matching and the proposed metastable cache cliff. Do not designate a repeated
cache miss or an unstable small timing difference as a confirmed state.
