# SPDX-License-Identifier: Apache-2.0
"""Serializable SSA structures for RouteIR."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional


@dataclass(frozen=True)
class IRRef:
    name: str

    def to_dict(self) -> dict[str, str]:
        return {"ref": self.name}


def encode_value(value: Any) -> Any:
    if isinstance(value, IRRef):
        return value.to_dict()
    if isinstance(value, tuple):
        return {"tuple": [encode_value(item) for item in value]}
    if isinstance(value, list):
        return [encode_value(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): encode_value(item) for key, item in value.items()}
    if isinstance(value, slice):
        return {
            "slice": [encode_value(value.start), encode_value(value.stop), encode_value(value.step)]
        }
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return {"literal": repr(value), "type": type(value).__name__}


def references(value: Any) -> Iterable[str]:
    if isinstance(value, IRRef):
        yield value.name
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from references(item)
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from references(item)
    elif isinstance(value, slice):
        yield from references(value.start)
        yield from references(value.stop)
        yield from references(value.step)


@dataclass
class IRNode:
    name: str
    op: str
    target_name: str
    args: Any = ()
    kwargs: Mapping[str, Any] = field(default_factory=dict)
    shape: Optional[tuple[Any, ...]] = None
    dtype: Optional[str] = None
    device: Optional[str] = None
    layout: Optional[str] = None
    effects: tuple[str, ...] = ()
    phase: str = "shared"
    runtime_target: Any = field(default=None, repr=False, compare=False)

    def dependencies(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*references(self.args), *references(self.kwargs))))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "op": self.op,
            "target": self.target_name,
            "args": encode_value(self.args),
            "kwargs": encode_value(dict(self.kwargs)),
            "shape": list(self.shape) if self.shape is not None else None,
            "dtype": self.dtype,
            "device": self.device,
            "layout": self.layout,
            "effects": list(self.effects),
            "phase": self.phase,
        }


@dataclass
class RouteGraph:
    name: str
    architecture: str
    nodes: list[IRNode]
    source_module: Any = field(default=None, repr=False, compare=False)
    schema_version: str = "routeir.v1"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        seen: set[str] = set()
        output_count = 0
        for node in self.nodes:
            if node.name in seen:
                raise ValueError(f"duplicate RouteIR SSA name: {node.name}")
            missing = set(node.dependencies()) - seen
            if missing:
                raise ValueError(f"RouteIR node {node.name} references unknown values: {sorted(missing)}")
            seen.add(node.name)
            output_count += int(node.op == "output")
        if output_count != 1 or not self.nodes or self.nodes[-1].op != "output":
            raise ValueError("RouteIR graph requires exactly one terminal output node")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "architecture": self.architecture,
            "nodes": [node.to_dict() for node in self.nodes],
            "metadata": dict(self.metadata),
        }
