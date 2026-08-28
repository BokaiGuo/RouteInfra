# SPDX-License-Identifier: Apache-2.0
"""Torch fallback lowering for RouteIR."""

from __future__ import annotations

from typing import Any, Mapping

from .types import IRRef


def _resolve(value: Any, environment: Mapping[str, Any]) -> Any:
    if isinstance(value, IRRef):
        return environment[value.name]
    if isinstance(value, tuple):
        return tuple(_resolve(item, environment) for item in value)
    if isinstance(value, list):
        return [_resolve(item, environment) for item in value]
    if isinstance(value, dict):
        return {key: _resolve(item, environment) for key, item in value.items()}
    if isinstance(value, slice):
        return slice(
            _resolve(value.start, environment),
            _resolve(value.stop, environment),
            _resolve(value.step, environment),
        )
    return value


def _get_attr(root: Any, target: str) -> Any:
    value = root
    for atom in target.split("."):
        value = getattr(value, atom)
    return value


class RouteIRExecutor:
    """Execute a full RouteIR graph using Torch callables and modules."""

    def __init__(self, artifact: Any) -> None:
        self.artifact = artifact

    def run(self, *args: Any, **kwargs: Any) -> Any:
        if self.artifact.compiled_callable is not None:
            return self.artifact.compiled_callable(*args, **kwargs)
        graph = self.artifact.graph
        environment: dict[str, Any] = {}
        positional = iter(args)
        for node in graph.nodes:
            if node.op == "placeholder":
                environment[node.name] = kwargs[node.target_name] if node.target_name in kwargs else next(positional)
                continue
            resolved_args = _resolve(node.args, environment)
            resolved_kwargs = _resolve(dict(node.kwargs), environment)
            if node.op == "get_attr":
                result = _get_attr(graph.source_module, str(node.runtime_target))
            elif node.op == "call_module":
                result = graph.source_module.get_submodule(str(node.runtime_target))(*resolved_args, **resolved_kwargs)
            elif node.op == "call_function":
                result = node.runtime_target(*resolved_args, **resolved_kwargs)
            elif node.op == "call_method":
                receiver, *remaining = resolved_args
                result = getattr(receiver, str(node.runtime_target))(*remaining, **resolved_kwargs)
            elif node.op == "output":
                return _resolve(node.args[0], environment)
            else:
                raise RuntimeError(f"unsupported RouteIR op: {node.op}")
            environment[node.name] = result
        raise RuntimeError("RouteIR graph completed without output")
