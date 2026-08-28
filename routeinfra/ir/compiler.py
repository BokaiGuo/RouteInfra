# SPDX-License-Identifier: Apache-2.0
"""RouteIR compilation orchestration and manifest cache."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch

from .frontend import import_exported, import_fx
from .passes import MemoryPlan, plan_memory
from .types import RouteGraph


@dataclass
class CompiledArtifact:
    graph: RouteGraph
    backend: str
    memory_plan: MemoryPlan
    cache_key: str
    compiled_callable: Any = None

    def manifest(self) -> dict[str, Any]:
        return {
            "cache_key": self.cache_key,
            "backend": self.backend,
            "graph": self.graph.to_dict(),
            "memory_plan": self.memory_plan.to_dict(),
        }


class RouteCompiler:
    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)

    def compile(
        self,
        model: torch.nn.Module | Any,
        example_inputs: Sequence[Any],
        *,
        architecture: str,
        backend: str = "torch",
    ) -> CompiledArtifact:
        if backend not in {"torch", "inductor"}:
            raise ValueError(f"unsupported RouteIR backend: {backend}")
        if hasattr(model, "graph_signature") and hasattr(model, "module"):
            graph = import_exported(model, example_inputs, architecture=architecture)
        else:
            graph = import_fx(model, example_inputs, architecture=architecture)
        memory_plan = plan_memory(graph)
        digest_payload = json.dumps(
            {"backend": backend, "graph": graph.to_dict()}, sort_keys=True, separators=(",", ":")
        )
        cache_key = hashlib.sha256(digest_payload.encode("utf-8")).hexdigest()[:24]
        compiled_callable = None
        if backend == "inductor":
            compiled_callable = torch.compile(graph.source_module, backend="inductor", fullgraph=True)
        artifact = CompiledArtifact(
            graph=graph,
            backend=backend,
            memory_plan=memory_plan,
            cache_key=cache_key,
            compiled_callable=compiled_callable,
        )
        target = self.cache_dir / cache_key
        target.mkdir(parents=True, exist_ok=True)
        (target / "manifest.json").write_text(
            json.dumps(artifact.manifest(), indent=2, sort_keys=True), encoding="utf-8"
        )
        return artifact
