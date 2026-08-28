from __future__ import annotations

import json

import pytest
import torch
from torch import nn

from routeinfra.ir import RouteCompiler, RouteIRExecutor, import_fx


class TinyDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(8)
        self.up = nn.Linear(8, 16, bias=False)
        self.down = nn.Linear(16, 8, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.norm(hidden_states)
        hidden_states = torch.nn.functional.silu(self.up(hidden_states))
        return self.down(hidden_states) + residual


@pytest.mark.parametrize("architecture", ["llama", "qwen2", "mixtral"])
def test_routeir_full_graph_torch_lowering_matches_eager(tmp_path, architecture) -> None:
    torch.manual_seed(7)
    model = TinyDecoder().eval()
    inputs = (torch.randn(2, 4, 8),)
    compiler = RouteCompiler(cache_dir=tmp_path)

    artifact = compiler.compile(model, inputs, architecture=architecture, backend="torch")
    actual = RouteIRExecutor(artifact).run(*inputs)

    torch.testing.assert_close(actual, model(*inputs))
    assert artifact.graph.architecture == architecture
    assert artifact.graph.nodes[-1].op == "output"
    assert all(node.target_name for node in artifact.graph.nodes)
    assert artifact.memory_plan.allocations
    assert (tmp_path / artifact.cache_key / "manifest.json").is_file()


def test_routeir_dead_code_elimination_and_serializable_manifest() -> None:
    class DeadCode(nn.Module):
        def forward(self, value):
            unused = torch.neg(value)
            return torch.relu(value)

    graph = import_fx(DeadCode(), (torch.ones(2),), architecture="llama")

    assert all(node.target_name != "neg" for node in graph.nodes)
    payload = graph.to_dict()
    json.dumps(payload)
    assert payload["schema_version"] == "routeir.v1"


def test_routeir_rejects_unsupported_architecture(tmp_path) -> None:
    with pytest.raises(ValueError, match="unsupported architecture"):
        RouteCompiler(cache_dir=tmp_path).compile(
            TinyDecoder(),
            (torch.randn(1, 2, 8),),
            architecture="bert",
        )
