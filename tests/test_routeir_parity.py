from __future__ import annotations

import torch
from torch import nn

from routeinfra.ir import RouteCompiler, check_routeir_parity


class TinyLogits(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(6, 5)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.projection(hidden_states)


def test_routeir_parity_reports_logits_and_greedy_tokens(tmp_path) -> None:
    torch.manual_seed(13)
    model = TinyLogits().eval()
    inputs = (torch.randn(3, 7, 6),)
    artifact = RouteCompiler(tmp_path).compile(model, inputs, architecture="qwen2")
    report = check_routeir_parity(artifact, inputs, reference=model)
    assert report.passed
    assert report.logits_close
    assert report.greedy_tokens_equal
    assert report.compared_shapes == ((3, 7, 5),)
    assert report.to_dict()["compared_shapes"] == [[3, 7, 5]]


def test_routeir_parity_rejects_shape_mismatch(tmp_path) -> None:
    model = TinyLogits().eval()
    inputs = (torch.randn(1, 2, 6),)
    artifact = RouteCompiler(tmp_path).compile(model, inputs, architecture="llama")
    report = check_routeir_parity(artifact, inputs, reference=lambda value: value[..., :2])
    assert not report.passed
    assert "shape mismatch" in (report.failure_detail or "")
