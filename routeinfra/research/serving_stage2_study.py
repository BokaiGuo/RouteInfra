# SPDX-License-Identifier: Apache-2.0
"""Stage-2 policy comparisons over attested experiment forks."""

import hashlib
import math
from statistics import mean

from .serving_forks import ActionEvidence
from .serving_probe_policy import KEEP


def short_window_gate(actions: dict[str, ActionEvidence], *, required_gain: float) -> dict:
    """D requires a real speedup, but every admissible switch must lose money."""
    if not math.isfinite(required_gain) or required_gain <= 0 or KEEP in actions:
        raise ValueError("invalid D gate")
    gross = {k: a.service_delta for k, a in actions.items() if a.admissible}
    net = {k: gross[k] - math.fsum(actions[k].transition_costs) for k in gross}
    return {"eligible": any(v >= required_gain for v in gross.values()) and all(v < 0 for v in net.values()),
            "gross": gross, "net": net, "rejected": sorted(set(actions) - gross.keys())}


def dag_inputs(trace, *, completed=()):
    """Same producer-known facts for structured and text arms; no outcome labels."""
    done = set(completed)
    if not done <= {stage.key for stage in trace}:
        raise ValueError("unknown completed stage")
    future = [stage for stage in trace if stage.key not in done]
    sizes = [s.declared_result_size for s in future if s.tool_kind]
    numeric = [int(size) for size in sizes if isinstance(size, str) and size.isdecimal()]
    facts = {
        "remaining_stages": float(len(future)),
        "ready_stages": float(sum(set(s.parents) <= done for s in future)),
        "remaining_tool_stages": float(sum(bool(s.tool_kind) for s in future)),
        "declared_future_result_size": float(sum(numeric)),
        "unknown_numeric_result_sizes": float(len(sizes) - len(numeric)),
        "next_declared_wait_s": min((s.tool_wait_s for s in future
                                     if s.tool_kind and set(s.parents) <= done), default=0),
    }
    edges = [{"id": i, "parents": [j for j, p in enumerate(future) if p.key in s.parents],
              "tool_kind": s.tool_kind, "declared_result_size": s.declared_result_size}
             for i, s in enumerate(future)]
    # Expose topology as structured edges to any baseline that consumes it.
    return facts, edges


async def run_case(harness, *, gate_receipt, planner, rule_factory, bandit_factory, baseline_factory=None,
                   seed=0):
    """Compare policies on one frozen case; failed gate stays in the denominator."""
    if (gate_receipt.get("family") != harness.family or gate_receipt.get("split") != "holdout"):
        raise ValueError("missing independent holdout receipt for this family")
    if gate_receipt.get("eligible") is not True:
        return {"family": harness.family, "evaluated": False, "gate": gate_receipt}
    order = hashlib.sha256(f"{seed}:{harness.family}".encode()).digest()[0] % 2 == 0
    static = await harness.prior(planner, show_semantics=True)
    receipts = getattr(planner, "calls", None)
    start = len(receipts) if receipts is not None else None
    pair = await harness.track1(planner, informed_first=order, show_semantics=True)
    pair["shared_shadow_probe_contrasts"] = {
        "informed_minus_blind": pair["net_gain_delta"],
        "blind_minus_no_probe": pair["arms"]["blind"]["net_gain"] - static["net_gain"],
        "informed_minus_no_probe": pair["arms"]["informed"]["net_gain"] - static["net_gain"],
    } if "arms" in pair else None
    if receipts is not None:
        calls = receipts[start:]
        lengths = [c["input_tokens"] for c in calls]
        pair["prompt_token_audit"] = {
            "counts_in_execution_order": lengths,
            "matched": len(lengths) == 2 and lengths[0] is not None and lengths[0] == lengths[1],
            "informed_first": order,
        }
    pair["feedback_delivered"] = not (pair.get("shared_probe") or {}).get("error")
    # Each factory receives a visibility selector so structured DAG features
    # can be used on the same side of the comparison as planner text.
    variants = [
        ("llm_metrics", planner, False), ("llm_dag", planner, True),
        ("rule", rule_factory(True), True), ("bandit", bandit_factory(True), True),
        ("rule_metrics", rule_factory(False), False), ("bandit_metrics", bandit_factory(False), False),
    ]
    if baseline_factory is not None:
        variants.append(("fixed", baseline_factory(True), True))
    operating = {}
    for label, policy, visible in (variants if order else reversed(variants)):
        operating[label] = await harness.track2(policy, show_semantics=visible)
    return {
        "family": harness.family, "evaluated": True, "gate": gate_receipt,
        "round0": static, "track1": pair, "track2": operating,
        "gain_round0": static["net_gain"], "gain_post_feedback": pair["net_gain_delta"],
    }


def summarize(rows):
    rows = tuple(rows)
    if len({r["family"] for r in rows}) != len(rows):
        raise ValueError("aggregate by family before summarizing")
    scored = [r for r in rows if r["evaluated"]]
    def avg(values):
        return mean(values) if scored else None
    return {"scheduled": len(rows), "evaluated": len(scored),
            "ineligible_families": [r["family"] for r in rows if not r["evaluated"]],
            "matched_feedback_families": sum(
                r["track1"]["feedback_delivered"]
                and r["track1"].get("prompt_token_audit", {}).get("matched", False) for r in scored
            ),
            "action_flip_rate": avg(r["track1"]["action_flip"] for r in scored),
            "round0_net": avg(r["gain_round0"] for r in scored),
            "post_feedback_net": avg(r["gain_post_feedback"] for r in scored),
            "track2_net": {label: mean(r["track2"][label]["net_gain"] for r in scored)
                           for label in sorted(set.intersection(*(set(r["track2"]) for r in scored)))}
            if scored else {}}
