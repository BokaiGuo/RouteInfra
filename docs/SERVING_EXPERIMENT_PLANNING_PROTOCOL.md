# RouteInfra research protocol: paid information for serving decisions

The experiment is about selecting an intervention, not replacing the online
scheduler. At a frozen decision point a policy can hold, act without a probe,
or buy a probe and subsequently act or hold. The execution and acceptance
rules do not depend on which policy proposed the action.

## Mechanism gate before model calls

Keep the existing observations separate: A/B symptom matching has not passed;
the measured single-replica cutover is real, but the original C steady-state
gain did not pass the counterbalanced confirmation. The repeated-readback
experiment changes the number of pressured resumes at fixed pool sizes.
Even a pass would establish a local mechanism and candidate effect size, not
agentic serving hysteresis or the value of LLM feedback.

For a separate path-dependence experiment, freeze a common post-burst offered
load and collect replicated **no-burst → common load** and **burst → common
load** runs from freshly reconstructed parent states. Counterbalance order.
The burst is removed at a fixed trace frontier, not when observed latency
crosses a chosen threshold. Keep the offered arrivals fixed and measure
completions, backlog, active-session lifetime, prefix hits or recomputation,
and KV occupancy/readback. Pre-register the recovery horizon and a persistence
threshold calibrated on no-burst repeats. Include an ordinary queue-drain
control: a longer backlog alone is not evidence of a self-sustaining cache
feedback loop. Cross both histories with a bounded, reversible admission
intervention; measure recovery after that intervention is withdrawn as well.
If the gap disappears during ordinary drain, report transient recovery, not
metastability.

The existing `serving_forks.py` provides DAG replay, fresh process isolation,
parent attestation, paid probes and blind/informed views. For serving beyond
the mechanism pilot, freeze request token IDs, generation limits and recorded
tool outputs. Release dependent stages from actual parent completion and
retain exogenous arrivals on the recorded clock. A backend that can force
tokens must preserve decode work and attest it; otherwise audit exact output
identity and retain mismatches as failures. Text digests or token counts
alone do not establish token-wise replay. Restart and rewarm do not imply an
identical parent: attest the relevant cache, queue and session state before
including a fork. Do not expose hidden intervention labels in the digest or
in the semantic context shown to the policy.

## Evaluation and accounting

1. **Information contrast.** Share the initial paid probe across a
   blind/informed pair; charge both, freeze the menu, balance presentation
   order and match model invocation and token budgets. Record the initial
   action, the revised action, and independent outcomes, including wrong
   changes and wrong stops.
2. **Operational contrast.** Let policies decide whether to buy any probe.
   Include hold, direct action and a cost-aware non-LLM policy under the
   same wall/resource budget. Cross feedback visibility with workflow-context
   visibility only after the mechanism gate; provide a classical policy with
   engineered stage/dependency features and include a semantic-context-only
   ablation. Hold out whole workflow families, not requests.
3. **Absolute utility first.** Use a single prespecified unit. Debit incurred
   decision, measurement, failure and recovery costs once. An inadmissible
   action may retain the parent but does not recover money already spent.
   Keep probe cost out of the operator comparison only if expressly shared
   and still report it in absolute scoring.
4. **Oracle and normalization.** The finite-menu hindsight oracle knows
   independent outcomes without a probe. It pays the same physical
   transition costs and obeys the same correctness and SLO gates. Hold is
   the zero reference; the classical policy is a measured baseline, not a
   mathematical lower bound. `NDE = net_gain / oracle_net_gain` relative to
   hold when profitable headroom is positive, otherwise null. Zero-headroom
   states remain in absolute utility, regret and stop metrics. Do not clip
   negative values or treat the menu oracle as a bound over unsearched
   policies.

Keep the old C identifier for the cutover economics receipts; call the new
path-dependence fixture `cliff` until it passes its own mechanism gate.
Do not label a portable replay contract as a reproduction of an external
benchmark, or a process restart as an engine hot reload.
