# SPDX-License-Identifier: Apache-2.0
"""Correctness-preserving RouteIR analysis and transformation passes."""

from __future__ import annotations

from dataclasses import dataclass

from .types import RouteGraph


def eliminate_dead_code(graph: RouteGraph) -> RouteGraph:
    if not graph.nodes:
        return graph
    by_name = {node.name: node for node in graph.nodes}
    live: set[str] = {node.name for node in graph.nodes if node.op == "output" or node.effects}
    pending = list(live)
    while pending:
        name = pending.pop()
        node = by_name[name]
        for dependency in node.dependencies():
            if dependency not in live:
                live.add(dependency)
                pending.append(dependency)
    graph.nodes[:] = [node for node in graph.nodes if node.name in live]
    return graph


@dataclass(frozen=True)
class MemoryAllocation:
    value: str
    slot: int
    first_use: int
    last_use: int

    def to_dict(self) -> dict[str, int | str]:
        return {
            "value": self.value,
            "slot": self.slot,
            "first_use": self.first_use,
            "last_use": self.last_use,
        }


@dataclass(frozen=True)
class MemoryPlan:
    allocations: tuple[MemoryAllocation, ...]
    peak_slots: int

    def to_dict(self) -> dict:
        return {
            "allocations": [item.to_dict() for item in self.allocations],
            "peak_slots": self.peak_slots,
        }


def plan_memory(graph: RouteGraph) -> MemoryPlan:
    last_uses: dict[str, int] = {}
    for index, node in enumerate(graph.nodes):
        for dependency in node.dependencies():
            last_uses[dependency] = index

    free_slots: list[int] = []
    active: dict[str, int] = {}
    allocations: list[MemoryAllocation] = []
    next_slot = 0
    peak = 0
    for index, node in enumerate(graph.nodes):
        for value in list(active):
            if last_uses.get(value, index) < index:
                free_slots.append(active.pop(value))
        if node.op in {"placeholder", "get_attr", "output"}:
            continue
        slot = free_slots.pop() if free_slots else next_slot
        if slot == next_slot:
            next_slot += 1
        active[node.name] = slot
        allocations.append(
            MemoryAllocation(
                value=node.name,
                slot=slot,
                first_use=index,
                last_use=last_uses.get(node.name, index),
            )
        )
        peak = max(peak, len(active))
    return MemoryPlan(tuple(allocations), peak)
