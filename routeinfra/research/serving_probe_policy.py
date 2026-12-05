# SPDX-License-Identifier: Apache-2.0
"""Frozen conditional rules and contextual Bayesian value of information."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

KEEP = "keep"


@dataclass(frozen=True)
class Decision:
    kind: str  # action or probe
    key: str
    estimated_value: float


@dataclass(frozen=True)
class ProbeOption:
    price: float
    wall_cap_s: float


def conditional_rule(
    *, remaining: int, queue_fraction: float | None, kv_fraction: float | None,
    savings_per_workflow: Mapping[str, float], transition_cost: Mapping[str, float],
    allowed: frozenset[str], threshold: float, separation: float,
) -> Decision:
    """Apply only calibration-frozen rates, with abstention under ambiguous evidence."""
    if queue_fraction is None or kv_fraction is None or remaining <= 0:
        return Decision("action", KEEP, 0)
    ranked = sorted(((queue_fraction, "prefill"), (kv_fraction, "kv")), reverse=True)
    (signal, action), (rival, _) = ranked
    if signal < threshold or signal - rival <= separation or action not in allowed:
        return Decision("action", KEEP, 0)
    if action not in savings_per_workflow or action not in transition_cost:
        return Decision("action", KEEP, 0)
    value = remaining * savings_per_workflow[action] - transition_cost[action]
    return Decision("action", action, value) if value > 0 else Decision("action", KEEP, 0)


def conditional_probe_rule(
    action: Decision, *, observed: frozenset[str], ambiguous: bool,
    phase_value: float, hardware_value: float,
    probes: Mapping[str, ProbeOption], remaining_wall_s: float,
) -> Decision:
    """Frozen rule tree: buy the cheap discriminator before escalating."""
    key, value = ("phase", phase_value) if "phase" not in observed else ("hardware", hardware_value)
    if key == "hardware" and not ambiguous:
        return action
    option = probes.get(key)
    if (option is not None and key not in observed
            and 0 < option.wall_cap_s <= remaining_wall_s
            and math.isfinite(option.price) and option.price >= 0
            and math.isfinite(value) and value > option.price):
        return Decision("probe", key, action.estimated_value + value - option.price)
    return action


@dataclass(frozen=True)
class CalibrationRow:
    family: str
    context: tuple[float, ...]  # standardized using only the calibration split
    outcomes: tuple[tuple[str, str], ...]  # frozen bins, including timeout/missing
    gains: tuple[tuple[str, float], ...]  # comparable utility, including transition


class ContextualVOI:
    """Finite-menu Bayesian lookahead over weighted calibration scenarios.

    This is a contextual Bayesian decision baseline, not a continuous GP-BO
    implementation. Each probe may be purchased at most once.
    """

    def __init__(self, rows: tuple[CalibrationRow, ...], bandwidth: float = 1,
                 min_families: int = 3, max_distance: float = 3):
        if (not rows or not math.isfinite(bandwidth) or bandwidth <= 0
                or min_families < 1 or not math.isfinite(max_distance) or max_distance <= 0):
            raise ValueError("invalid calibration")
        shape = len(rows[0].context)
        if not shape or any(
            not r.family or len(r.context) != shape
            or any(not math.isfinite(v) for v in r.context)
            or len(dict(r.outcomes)) != len(r.outcomes)
            or len(dict(r.gains)) != len(r.gains)
            or any(a == KEEP or not math.isfinite(v) for a, v in r.gains)
            for r in rows
        ):
            raise ValueError("malformed calibration rows")
        self.rows, self.bandwidth = rows, bandwidth
        self.min_families, self.max_distance = min_families, max_distance

    def choose(self, *, family: str, context: tuple[float, ...],
               observed: Mapping[str, str], allowed: frozenset[str],
               probes: Mapping[str, ProbeOption], remaining_wall_s: float) -> Decision:
        if any(row.family == family for row in self.rows):
            raise ValueError("evaluation family appears in calibration")
        if len(context) != len(self.rows[0].context) or any(not math.isfinite(x) for x in context):
            raise ValueError("invalid decision context")
        neighbors = []
        multiplicity: dict[str, int] = {}
        for row in self.rows:
            distance = math.dist(context, row.context)
            if distance > self.max_distance or any(dict(row.outcomes).get(k) != v for k, v in observed.items()):
                continue
            neighbors.append((row, math.exp(-0.5 * (distance / self.bandwidth) ** 2)))
            multiplicity[row.family] = multiplicity.get(row.family, 0) + 1
        weighted = [(r, w / multiplicity[r.family]) for r, w in neighbors if w > 0]

        def best(items) -> Decision:
            incumbent = Decision("action", KEEP, 0)
            if len({r.family for r, _ in items}) < self.min_families:
                return incumbent
            weight = math.fsum(w for _, w in items)
            for action in sorted(allowed - {KEEP}):
                values = [(dict(r.gains).get(action), w) for r, w in items]
                if any(v is None for v, _ in values):
                    continue
                gain = math.fsum(v * w for v, w in values) / weight
                if gain > incumbent.estimated_value:
                    incumbent = Decision("action", action, gain)
            return incumbent

        current = best(weighted)
        total = math.fsum(w for _, w in weighted)
        if len({r.family for r, _ in weighted}) < self.min_families:
            return current
        choice = current
        for probe, option in sorted(probes.items()):
            if (not math.isfinite(option.price) or option.price < 0
                    or not 0 < option.wall_cap_s <= remaining_wall_s or probe in observed):
                continue
            branches: dict[str, list] = {}
            for row, weight in weighted:
                result = dict(row.outcomes).get(probe, "missing")
                branches.setdefault(result, []).append((row, weight))
            post = math.fsum(math.fsum(w for _, w in branch) / total * best(branch).estimated_value
                             for branch in branches.values())
            value = post - option.price
            if value > choice.estimated_value:
                choice = Decision("probe", probe, value)
        return choice
