# SPDX-License-Identifier: Apache-2.0
"""Offline decision-aware experiments with physically replayable interventions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import fsum, isfinite
from typing import Protocol


class Kind(str, Enum):
    SENSE = "sense"
    REASON = "reason"
    ACT = "act"
    HOLD = "hold"
    STOP = "stop"


@dataclass(frozen=True)
class Choice:
    kind: Kind
    key: str = ""


@dataclass(frozen=True)
class Workflow:
    key: str
    elapsed_s: float
    deadline_s: float
    succeeded: bool


@dataclass(frozen=True)
class Cost:
    """Only off-path GPU time and external tokens are additional utility costs."""

    wall_s: float
    gpu_s: float = 0
    tokens: int = 0

    def __post_init__(self):
        if (any(not isfinite(v) or v < 0 for v in (self.wall_s, self.gpu_s))
                or type(self.tokens) is not int or self.tokens < 0):
            raise ValueError("invalid cost")


@dataclass(frozen=True)
class Outcome:
    workflows: tuple[Workflow, ...]
    cost: Cost = Cost(0)


@dataclass(frozen=True)
class Utility:
    completion: float
    latency_s: float
    deadline_miss: float
    failure: float
    gpu_s: float
    token: float

    def __post_init__(self):
        if any(not isfinite(v) or v < 0 for v in self.__dict__.values()):
            raise ValueError("invalid unit conversion")

    def price(self, cost: Cost) -> float:
        return self.gpu_s * cost.gpu_s + self.token * cost.tokens

    def score(self, outcome: Outcome) -> dict:
        rows = outcome.workflows
        if (not rows or len({x.key for x in rows}) != len(rows)
                or any(not x.key or type(x.succeeded) is not bool
                       or not isfinite(x.elapsed_s) or x.elapsed_s < 0
                       or not isfinite(x.deadline_s) or x.deadline_s <= 0 for x in rows)):
            raise ValueError("invalid or missing workflow outcomes")
        success = sum(x.succeeded for x in rows)
        misses = sum(not x.succeeded or x.elapsed_s > x.deadline_s for x in rows)
        elapsed = fsum(x.elapsed_s for x in rows)
        return {"net": (self.completion * success - self.latency_s * elapsed
                        - self.deadline_miss * misses - self.failure * (len(rows) - success)
                        - self.price(outcome.cost)),
                "success": success, "misses": misses, "failures": len(rows) - success,
                "elapsed_s": elapsed}


@dataclass(frozen=True)
class Snapshot:
    digest: str
    family: str
    free: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class Option:
    choice: Choice
    cap: Cost


@dataclass(frozen=True)
class Observation:
    value: str | None
    cost: Cost


class Environment(Protocol):
    async def restore(self, snapshot: Snapshot) -> Snapshot: ...
    async def observe(self, choice: Choice) -> Observation: ...
    async def rollout(self, choice: Choice) -> Outcome: ...


@dataclass(frozen=True)
class View:
    free: tuple[tuple[str, float], ...]
    observed: tuple[tuple[Choice, str | None], ...]
    remaining_wall_s: float
    menu: tuple[Option, ...]


TERMINAL = frozenset((Kind.ACT, Kind.HOLD, Kind.STOP))
HOLD = Choice(Kind.HOLD)
STOP = Choice(Kind.STOP)


async def run_arm(env, snapshot, policy, options, *, utility, wall_s, forced=None, reveal=True):
    """Run a fresh fork. Forced-blind can change the fork but cannot reveal data."""
    if not isfinite(wall_s) or wall_s < 0:
        raise ValueError("invalid wall budget")
    options = tuple(options)
    menu = {opt.choice: opt for opt in options}
    if (len(menu) != len(options) or any(not opt.choice.key
            or opt.choice.kind not in (Kind.SENSE, Kind.REASON, Kind.ACT) for opt in options)):
        raise ValueError("invalid menu")
    if forced is not None and (forced not in menu or forced.kind != Kind.SENSE):
        raise ValueError("forced observation must be a registered probe")
    if await env.restore(snapshot) != snapshot:
        raise ValueError("fork failed parent attestation")
    remaining, events, seen = wall_s, [], {}
    while True:
        visible_menu = tuple(o for key, o in menu.items() if key not in seen and o.cap.wall_s <= remaining)
        mandated = forced is not None
        choice = forced if mandated else policy(View(snapshot.free, tuple(seen.items()), remaining, visible_menu))
        visible = reveal if mandated else True
        forced = None
        if choice not in (HOLD, STOP) and choice not in {o.choice for o in visible_menu}:
            if mandated:
                raise ValueError("forced probe outside budget")
            events.append({"error": "unavailable_decision"})
            choice = HOLD
        if choice.kind in TERMINAL:
            outcome = await env.rollout(HOLD if choice == STOP else choice)
            if choice.kind == Kind.ACT and outcome.cost.wall_s > menu[choice].cap.wall_s:
                events.append({"error": "act_wall_cap_exceeded"})
            raw = utility.score(outcome)
            explicit = fsum(e["price"] for e in events if "price" in e)
            return {"choice": choice, "events": events, "outcome": outcome,
                    "net": raw["net"] - explicit, "physical": raw}
        result = await env.observe(choice)
        cap = menu[choice].cap
        remaining = max(0, remaining - result.cost.wall_s)
        events.append({"choice": choice, "cost": result.cost, "price": utility.price(result.cost),
                       "observation": result.value, "revealed": visible})
        seen[choice] = result.value if visible else None
        if result.cost.wall_s > cap.wall_s:
            events[-1]["error"] = "observation_wall_cap_exceeded"
            policy = lambda _: HOLD


async def triplet(factory, snapshot, policy, options, *, utility, wall_s, probe,
                  order=("no_probe", "blind", "informed")):
    """Separate information value, paid disturbance and end-to-end value."""
    if len(order) != 3 or set(order) != {"no_probe", "blind", "informed"}:
        raise ValueError("invalid triplet order")
    options = tuple(o for o in options if o.choice.kind not in (Kind.SENSE, Kind.REASON)
                    or o.choice == probe)
    if not any(o.choice == probe and o.cap.wall_s <= wall_s for o in options):
        raise ValueError("fixed probe exceeds budget")
    # Policies cannot buy a replacement probe in this attribution experiment.
    def fixed_policy(view):
        terminal = tuple(o for o in view.menu if o.choice.kind == Kind.ACT)
        choice = policy(View(view.free, view.observed, view.remaining_wall_s, terminal))
        return choice if choice in (HOLD, STOP) or choice in {o.choice for o in terminal} else HOLD

    arms = {}
    identity = None
    for name in order:
        async with factory() as env:
            arms[name] = await run_arm(env, snapshot, fixed_policy, options, utility=utility, wall_s=wall_s,
                                       forced=None if name == "no_probe" else probe, reveal=name == "informed")
        cohort = {w.key: w.deadline_s for w in arms[name]["outcome"].workflows}
        if identity is not None and cohort != identity:
            raise ValueError("counterfactual workflow cohort mismatch")
        identity = cohort
    n, b, i = (arms[k]["net"] for k in ("no_probe", "blind", "informed"))
    # Blind − no probe also includes policy response to any observable delay.
    disturbance_isolated = arms["no_probe"]["choice"] == arms["blind"]["choice"]
    def paid(name):
        return fsum(e["price"] for e in arms[name]["events"] if "price" in e)

    return {"arms": arms, "information": i - b, "probe_path": b - n, "end_to_end": i - n,
            "information_before_probe_charge": arms["informed"]["physical"]["net"]
            - arms["blind"]["physical"]["net"],
            "probe_charge_delta": paid("informed") - paid("blind"),
            "action_flip": arms["blind"]["choice"] != arms["informed"]["choice"],
            "probe_path_same_action": disturbance_isolated}


def regret_vector(values: dict[str, float]) -> dict[str, float]:
    if not values or any(not isfinite(v) for v in values.values()):
        raise ValueError("missing/invalid counterfactual utilities")
    best = max(values.values())
    return {key: best - value for key, value in values.items()}


def decision_score(net, hold, oracle, *, epsilon=1e-9):
    if (any(not isfinite(x) for x in (net, hold, oracle, epsilon))
            or epsilon < 0 or oracle < hold):
        raise ValueError("invalid decision horizon")
    return {"net_vs_hold": net - hold, "regret": oracle - net,
            "nde": (net - hold) / (oracle - hold) if oracle - hold > epsilon else None}


def counterfactual_matrix(rows, choices, *, utility):
    """Score complete, independently measured (snapshot, action, outcome) rows.

    Missing cells and mismatched workflow cohorts are protocol errors. Performance
    failures should be represented by explicit unsuccessful Workflow records.
    """
    choices = tuple(choices)
    if (not choices or HOLD not in choices or len(set(choices)) != len(choices)
            or any(x != HOLD and x.kind != Kind.ACT for x in choices)):
        raise ValueError("invalid counterfactual menu")
    states = {}
    for snapshot, choice, outcome in rows:
        if not snapshot.digest or not snapshot.family or choice not in choices:
            raise ValueError("invalid counterfactual row")
        state = states.setdefault(snapshot.digest, {"snapshot": snapshot, "cells": {}})
        if state["snapshot"] != snapshot or choice in state["cells"]:
            raise ValueError("duplicate cell or conflicting snapshot")
        state["cells"][choice] = {"outcome": outcome, **utility.score(outcome)}
    if not states:
        raise ValueError("empty counterfactual matrix")
    for state in states.values():
        cells = state["cells"]
        if set(cells) != set(choices):
            raise ValueError("incomplete counterfactual matrix")
        cohorts = [
            {w.key: w.deadline_s for w in cell["outcome"].workflows} for cell in cells.values()
        ]
        if any(c != cohorts[0] for c in cohorts[1:]):
            raise ValueError("counterfactual workflow cohort mismatch")
        oracle = max(cell["net"] for cell in cells.values())
        for cell in cells.values():
            cell.update(decision_score(cell["net"], cells[HOLD]["net"], oracle))
    return states


@dataclass(frozen=True)
class Scenario:
    family: str
    weight: float
    outcomes: tuple[tuple[Choice, str | None], ...]
    utilities: tuple[tuple[Choice, float], ...]  # Relative to HOLD, including switch cost.


class BeliefPlanner:
    """Finite-horizon calibrated lookahead, with explicit measurement and reasoning fees."""

    def __init__(self, scenarios, utility, *, depth=2):
        self.scenarios = tuple(scenarios)
        self.utility, self.depth = utility, depth
        if not self.scenarios or type(depth) is not int or not 0 <= depth <= 3 or any(
            not s.family or not isfinite(s.weight) or s.weight <= 0
            or len(dict(s.outcomes)) != len(s.outcomes)
            or len(dict(s.utilities)) != len(s.utilities)
            or any(a.kind != Kind.ACT or not isfinite(v) for a, v in s.utilities)
            for s in self.scenarios
        ):
            raise ValueError("invalid belief model")

    def __call__(self, view):
        scenarios = tuple(s for s in self.scenarios if all(
            dict(s.outcomes).get(o, object()) == value for o, value in view.observed
        ))
        if not scenarios:
            return HOLD

        def search(rows, options, remaining, depth):
            total = fsum(s.weight for s in rows)
            best, value = HOLD, 0.
            for option in options:
                choice, cap = option.choice, option.cap
                if cap.wall_s > remaining:
                    continue
                if choice.kind == Kind.ACT:
                    values = [dict(s.utilities).get(choice) for s in rows]
                    if any(v is None for v in values):
                        continue
                    score = fsum(s.weight * v for s, v in zip(rows, values)) / total
                elif depth:
                    branches = {}
                    for s in rows:
                        outcomes = dict(s.outcomes)
                        if choice in outcomes:
                            branches.setdefault(outcomes[choice], []).append(s)
                    if sum(map(len, branches.values())) != len(rows):
                        continue
                    rest = tuple(o for o in options if o.choice != choice)
                    score = fsum(
                        fsum(s.weight for s in branch) / total
                        * search(branch, rest, remaining - cap.wall_s, depth - 1)[1]
                        for branch in branches.values()
                    ) - self.utility.price(cap)
                else:
                    continue
                if score > value:
                    best, value = choice, score
            return best, value

        return search(scenarios, view.menu, view.remaining_wall_s, self.depth)[0]
