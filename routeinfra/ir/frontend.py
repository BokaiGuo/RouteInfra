# SPDX-License-Identifier: Apache-2.0
"""PyTorch FX and torch.export frontends for RouteIR."""

from __future__ import annotations

import operator
from typing import Any, Mapping, Sequence

import torch
from torch import fx
from torch.fx.passes.shape_prop import ShapeProp

from .passes import eliminate_dead_code
from .types import IRNode, IRRef, RouteGraph

SUPPORTED_ARCHITECTURES = frozenset({"llama", "qwen2", "mixtral"})


def _target_name(target: Any, op: str) -> str:
    if op in {"placeholder", "get_attr", "call_module", "call_method"}:
        return str(target)
    if op == "output":
        return "output"
    return str(getattr(target, "__name__", None) or getattr(target, "__qualname__", None) or target)


def _convert(value: Any) -> Any:
    if isinstance(value, fx.Node):
        return IRRef(value.name)
    if isinstance(value, tuple):
        return tuple(_convert(item) for item in value)
    if isinstance(value, list):
        return [_convert(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _convert(item) for key, item in value.items()}
    if isinstance(value, slice):
        return slice(_convert(value.start), _convert(value.stop), _convert(value.step))
    return value


def _tensor_metadata(node: fx.Node) -> tuple[Any, Any, Any, Any]:
    metadata = node.meta.get("tensor_meta")
    if metadata is None:
        return None, None, None, None
    shape = tuple(str(item) if not isinstance(item, int) else item for item in metadata.shape)
    dtype = str(metadata.dtype).removeprefix("torch.")
    device = str(getattr(metadata, "device", "")) or None
    memory_format = str(getattr(metadata, "memory_format", "")) or None
    return shape, dtype, device, memory_format


def _effects(node: fx.Node) -> tuple[str, ...]:
    name = _target_name(node.target, node.op).lower()
    if node.op == "call_method" and name.endswith("_"):
        return ("mutation",)
    if any(marker in name for marker in ("copy_", "setitem", "append", "random", "dropout")):
        return ("side_effect",)
    return ()


def _phase(target_name: str) -> str:
    lowered = target_name.lower()
    if any(marker in lowered for marker in ("cache", "past_key", "paged", "radix")):
        return "kv"
    if any(marker in lowered for marker in ("sample", "multinomial", "topk")):
        return "sampling"
    return "shared"


def import_fx(
    module: torch.nn.Module | fx.GraphModule,
    example_inputs: Sequence[Any],
    *,
    architecture: str,
    graph_name: str | None = None,
) -> RouteGraph:
    normalized_architecture = architecture.strip().lower()
    if normalized_architecture not in SUPPORTED_ARCHITECTURES:
        raise ValueError(f"unsupported architecture: {architecture}")
    graph_module = module if isinstance(module, fx.GraphModule) else fx.symbolic_trace(module)
    try:
        ShapeProp(graph_module).propagate(*example_inputs)
    except Exception:
        pass
    nodes: list[IRNode] = []
    for node in graph_module.graph.nodes:
        target_name = _target_name(node.target, node.op)
        shape, dtype, device, layout = _tensor_metadata(node)
        nodes.append(
            IRNode(
                name=node.name,
                op=node.op,
                target_name=target_name,
                args=_convert(node.args),
                kwargs=_convert(node.kwargs),
                shape=shape,
                dtype=dtype,
                device=device,
                layout=layout,
                effects=_effects(node),
                phase=_phase(target_name),
                runtime_target=node.target,
            )
        )
    graph = RouteGraph(
        name=graph_name or module.__class__.__name__,
        architecture=normalized_architecture,
        nodes=nodes,
        source_module=graph_module,
        metadata={"frontend": "torch.fx", "full_graph": True},
    )
    eliminate_dead_code(graph)
    graph.validate()
    return graph


def import_exported(
    exported_program: Any,
    example_inputs: Sequence[Any],
    *,
    architecture: str,
) -> RouteGraph:
    if not hasattr(exported_program, "module"):
        raise TypeError("expected a torch.export.ExportedProgram")
    graph = import_fx(
        exported_program.module(),
        example_inputs,
        architecture=architecture,
        graph_name="exported_program",
    )
    graph.metadata = {**graph.metadata, "frontend": "torch.export"}
    return graph
