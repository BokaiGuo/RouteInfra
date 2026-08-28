# SPDX-License-Identifier: Apache-2.0
"""Numerical and greedy-token parity checks for RouteIR artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch

from .executor import RouteIRExecutor


@dataclass(frozen=True)
class RouteIRParityReport:
    passed: bool
    logits_close: bool
    greedy_tokens_equal: bool
    max_abs_error: float
    max_relative_error: float
    compared_shapes: tuple[tuple[int, ...], ...]
    failure_detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "logits_close": self.logits_close,
            "greedy_tokens_equal": self.greedy_tokens_equal,
            "max_abs_error": self.max_abs_error,
            "max_relative_error": self.max_relative_error,
            "compared_shapes": [list(shape) for shape in self.compared_shapes],
            "failure_detail": self.failure_detail,
        }


def check_routeir_parity(
    artifact: Any,
    inputs: Sequence[Any],
    *,
    reference: Callable[..., Any],
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> RouteIRParityReport:
    """Compare a RouteIR artifact with a reference logits-producing callable."""
    try:
        with torch.no_grad():
            expected = reference(*inputs)
            actual = RouteIRExecutor(artifact).run(*inputs)
        expected_logits = getattr(expected, "logits", expected)
        actual_logits = getattr(actual, "logits", actual)
        if not isinstance(expected_logits, torch.Tensor) or not isinstance(actual_logits, torch.Tensor):
            raise TypeError("parity outputs must be tensors or expose a tensor logits attribute")
        if expected_logits.shape != actual_logits.shape:
            raise ValueError(f"shape mismatch: expected {tuple(expected_logits.shape)}, got {tuple(actual_logits.shape)}")
        difference = (actual_logits - expected_logits).detach().float()
        denominator = expected_logits.detach().float().abs().clamp_min(1e-12)
        max_abs = float(difference.abs().max().item()) if difference.numel() else 0.0
        max_relative = float((difference.abs() / denominator).max().item()) if difference.numel() else 0.0
        logits_close = bool(torch.allclose(actual_logits, expected_logits, atol=atol, rtol=rtol))
        greedy_tokens_equal = bool(torch.equal(actual_logits.argmax(dim=-1), expected_logits.argmax(dim=-1)))
        passed = logits_close and greedy_tokens_equal
        return RouteIRParityReport(
            passed=passed,
            logits_close=logits_close,
            greedy_tokens_equal=greedy_tokens_equal,
            max_abs_error=max_abs,
            max_relative_error=max_relative,
            compared_shapes=(tuple(int(item) for item in actual_logits.shape),),
            failure_detail=None if passed else "logits or greedy-token parity failed",
        )
    except Exception as exc:
        return RouteIRParityReport(False, False, False, float("inf"), float("inf"), (), f"{type(exc).__name__}: {exc}")
