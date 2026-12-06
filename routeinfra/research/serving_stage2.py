# SPDX-License-Identifier: Apache-2.0
"""Stage-2 experiment controller; policies receive observations, never outcomes."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import asdict, dataclass
import math
import time

from .serving_forks import ActionEvidence, ForkFactory, PaidForks, Parent, Probe, decision_efficiency
from .serving_probe_policy import Decision, KEEP, ProbeOption

PROBE_0, PROBE_1, PROBE_2 = ("Probe_0", "Probe_1", "Probe_2")


def confirmation_evidence(
    workflow_latencies: tuple[tuple[float, float], ...], *,
    correctness_pass: bool, slo_pass: bool, memory_pass: bool,
    off_path_costs: tuple[float, ...] = (),
) -> ActionEvidence:
    """Pair complete workflows in utility-seconds, with in-path stalls included."""
    if not workflow_latencies or any(
        not math.isfinite(x) or x < 0 for pair in workflow_latencies for x in pair
    ):
        raise ValueError("missing or invalid paired workflow timing")
    return ActionEvidence(math.fsum(parent - child for parent, child in workflow_latencies),
                          off_path_costs, correctness_pass and slo_pass and memory_pass)


@dataclass(frozen=True)
class MemoryBound:
    """Conservative device byte reservation, including per-sequence block rounding."""

    available_bytes: int
    resident_bytes: int
    workspace_bytes: int
    block_tokens: int
    block_bytes: int
    peak_sequence_tokens: tuple[int, ...]

    def required_bytes(self) -> int:
        fields = (self.available_bytes, self.resident_bytes, self.workspace_bytes,
                  self.block_tokens, self.block_bytes, *self.peak_sequence_tokens)
        if any(type(x) is not int or x < 0 for x in fields) or min(self.block_tokens, self.block_bytes) == 0:
            raise ValueError("invalid memory bounds")
        blocks = sum((n + self.block_tokens - 1) // self.block_tokens for n in self.peak_sequence_tokens)
        return self.resident_bytes + self.workspace_bytes + self.block_bytes * blocks

    def fits(self) -> bool:
        return self.required_bytes() <= self.available_bytes


@dataclass(frozen=True)
class View:
    family: str
    context: tuple[float, ...]
    baseline: Mapping[str, float]
    observations: Mapping[str, Mapping[str, float] | None]
    allowed: frozenset[str]
    probes: Mapping[str, ProbeOption]
    remaining_s: float
    semantics: tuple[str, ...] = ()


Policy = Callable[[View], Awaitable[Decision]]


class SameParentForkHarness:
    """Track 1 shares a measured receipt; Track 2 buys probes on distinct forks."""

    def __init__(self, factory: ForkFactory, parent: Parent, *, family: str,
                 context: tuple[float, ...], probe_0: Mapping[str, float],
                 probes: tuple[Probe, ...], memory: Mapping[str, MemoryBound],
                 confirmation: Mapping[str, ActionEvidence], wall_budget_s: float,
                 decision_cap_s: float, utility_per_decision_second: float,
                 semantics: tuple[str, ...] = (),
                 probe_memory: Mapping[str, MemoryBound] | None = None,
                 dag_features: Mapping[str, float] | None = None):
        if (not family or not probe_0 or any(not math.isfinite(x) for x in (*context, *probe_0.values()))
                or any(not math.isfinite(x) or x <= 0 for x in (wall_budget_s, decision_cap_s))
                or not math.isfinite(utility_per_decision_second) or utility_per_decision_second < 0):
            raise ValueError("invalid experiment budget or context")
        if (len({p.key for p in probes}) != len(probes) or any(p.key not in (PROBE_1, PROBE_2) for p in probes)
                or set(memory) != set(confirmation) or KEEP in memory or any(not k for k in memory)):
            raise ValueError("invalid probe menu or incomplete action evidence")
        self.factory, self.parent = factory, parent
        self.family, self.context, self.baseline, self.semantics = family, context, dict(probe_0), semantics
        self.dag_features = dict(dag_features or {})
        if self.dag_features.keys() & self.baseline.keys() or any(
            not math.isfinite(v) for v in self.dag_features.values()
        ):
            raise ValueError("invalid or overlapping DAG feature")
        bounds = {} if probe_memory is None else dict(probe_memory)
        if not bounds.keys() <= {p.key for p in probes}:
            raise ValueError("memory bounds outside probe menu")
        self.probes = {p.key: p for p in probes if p.key not in bounds or bounds[p.key].fits()}
        self.masked_actions = sorted(set(memory) - {k for k, b in memory.items() if b.fits()})
        self.masked_probes = sorted({p.key for p in probes} - self.probes.keys())
        self.allowed = frozenset(k for k, bound in memory.items() if bound.fits())
        self.evidence = {k: confirmation[k] for k in self.allowed}
        self.wall_budget_s, self.decision_cap_s = wall_budget_s, decision_cap_s
        self.rate = utility_per_decision_second
        self.instances: set[str] = set()

    def _ledger(self):
        ledger = PaidForks(self.factory, self.parent, self.wall_budget_s)
        ledger.instances = self.instances
        return ledger

    async def _choose(self, policy, observed, available, deadline, *, show_semantics, view_budget=None):
        remaining = max(0.0, deadline - time.monotonic())
        timeout = min(self.decision_cap_s, remaining)
        if timeout <= 0:
            return Decision("action", KEEP, 0), 0.0, "budget_exhausted"
        baseline = self.baseline | (self.dag_features if show_semantics else {})
        view = View(self.family, self.context, baseline,
                    {k: None if v is None else dict(v) for k, v in observed.items()},
                    self.allowed, {k: ProbeOption(p.price, p.wall_cap_s) for k, p in available.items()},
                    remaining if view_budget is None else view_budget,
                    self.semantics if show_semantics else ())
        start, error = time.monotonic(), None
        try:
            choice = await asyncio.wait_for(policy(view), timeout)
            if (not isinstance(choice, Decision) or not math.isfinite(choice.estimated_value)
                    or not ((choice.kind == "action" and choice.key in self.allowed | {KEEP})
                            or (choice.kind == "probe" and choice.key in available))):
                raise ValueError("choice outside menu")
        except (ValueError, TimeoutError, OSError, RuntimeError, KeyError) as exc:
            choice, error = Decision("action", KEEP, 0), type(exc).__name__
        return choice, time.monotonic() - start, error

    def _score(self, action, decisions_s, receipts):
        costs = [p.price for p in receipts] + [self.rate * math.fsum(decisions_s)]
        score = decision_efficiency(self.evidence, None if action == KEEP else action, tuple(costs))
        deployed = action if action != KEEP and self.evidence[action].admissible else KEEP
        return {"choice": action, "accepted_action": deployed, "decision_wall_s": math.fsum(decisions_s),
                "decision_price": costs[-1], "probe_price": math.fsum(p.price for p in receipts),
                "confirmation": asdict(self.evidence[action]) if action != KEEP else None, **score}

    def _audit_context(self):
        return {"family": self.family, "parent": asdict(self.parent), "probe_0": dict(self.baseline),
                "wall_budget_s": self.wall_budget_s, "memory_masked_actions": self.masked_actions[:],
                "memory_masked_probes": self.masked_probes[:]}

    async def prior(self, policy: Policy, *, show_semantics: bool = True):
        """One unassisted proposal; run independently of both feedback arms."""
        choice, elapsed, error = await self._choose(
            policy, {}, {}, time.monotonic() + self.wall_budget_s,
            show_semantics=show_semantics, view_budget=self.wall_budget_s,
        )
        return self._audit_context() | self._score(choice.key, [elapsed], []) | {"error": error}

    async def track1(self, policy: Policy, *, informed_first: bool, show_semantics: bool = True):
        """One shared Probe_1, one decision per arm; caller supplies stateless policy."""
        if PROBE_1 not in self.probes:
            raise ValueError("shared probe absent or memory-masked")
        probe = self.probes[PROBE_1]
        if probe.wall_cap_s + self.decision_cap_s > self.wall_budget_s:
            raise ValueError("shared probe and decision do not fit budget")
        receipt = await self._ledger().buy(probe)
        arms = {}
        remaining = max(0., self.wall_budget_s - receipt.elapsed_s)
        for visible in (informed_first, not informed_first):
            deadline = time.monotonic() + remaining
            observed = {PROBE_1: dict(receipt.values) if visible and not receipt.error else None}
            choice, elapsed, error = await self._choose(policy, observed, {}, deadline,
                                                         show_semantics=show_semantics, view_budget=remaining)
            arms["informed" if visible else "blind"] = self._score(choice.key, [elapsed], [receipt]) | {"error": error}
        return {**self._audit_context(), "shared_probe": asdict(receipt), "arms": arms,
                "action_flip": arms["blind"]["choice"] != arms["informed"]["choice"],
                "net_gain_delta": arms["informed"]["net_gain"] - arms["blind"]["net_gain"]}

    async def track2(self, policy: Policy, *, show_semantics: bool = True):
        """Sequential menu with at most one purchase per probe and automatic fees."""
        ledger = self._ledger()
        observed, times, errors, path = {}, [], [], []

        def finish(action):
            return self._audit_context() | self._score(action, times, ledger.receipts) | {
                "decision_errors": errors, "decisions": path, "probes": [asdict(p) for p in ledger.receipts]}

        while True:
            left = ledger.deadline - time.monotonic()
            available = {k: p for k, p in self.probes.items()
                         if k not in observed and p.wall_cap_s + self.decision_cap_s <= left}
            choice, elapsed, error = await self._choose(policy, observed, available, ledger.deadline,
                                                         show_semantics=show_semantics)
            times.append(elapsed)
            path.append({"choice": asdict(choice), "prior_purchases": list(observed),
                         "decision_wall_s": elapsed, "error": error})
            if error:
                errors.append(error)
            if choice.kind == "action":
                return finish(choice.key)
            if time.monotonic() + available[choice.key].wall_cap_s + self.decision_cap_s > ledger.deadline:
                errors.append("budget_exhausted")
                return finish(KEEP)
            try:
                receipt = await ledger.buy(available[choice.key])
            except ValueError:  # The cap can cease to fit between selection and purchase.
                errors.append("budget_exhausted")
                return finish(KEEP)
            observed[choice.key] = dict(receipt.values) if not receipt.error else None
