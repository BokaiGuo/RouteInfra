from __future__ import annotations

import torch

from routeinfra.contracts import CapabilityState
from routeinfra.ir.kernels import KernelAutotuner, builtin_kernel_registry


def test_builtin_hotspot_kernels_match_torch_semantics() -> None:
    registry = builtin_kernel_registry()
    hidden = torch.randn(2, 4, 8)
    weight = torch.randn(8)

    variant = registry.select("rms_norm", device="cpu", dtype="float32")
    output = variant.implementation(hidden, weight, 1e-6)
    expected = hidden * torch.rsqrt(hidden.pow(2).mean(-1, keepdim=True) + 1e-6) * weight

    assert variant.state is CapabilityState.VERIFIED
    torch.testing.assert_close(output, expected)


def test_autotuner_emits_measured_receipt_and_rejects_wrong_kernel() -> None:
    registry = builtin_kernel_registry()
    registry.register(
        operator="rms_norm",
        name="wrong",
        backend="torch",
        state=CapabilityState.EXPERIMENTAL,
        implementation=lambda hidden, weight, eps: torch.zeros_like(hidden),
        devices={"cpu"},
        dtypes={"float32"},
    )
    hidden = torch.randn(2, 4, 8)
    weight = torch.randn(8)

    receipt = KernelAutotuner(registry).tune(
        "rms_norm",
        (hidden, weight, 1e-6),
        device="cpu",
        dtype="float32",
        repetitions=2,
        include_experimental=True,
    )

    assert receipt.selected_variant == "torch_rms_norm"
    wrong = next(item for item in receipt.measurements if item.variant == "wrong")
    assert not wrong.numerically_valid
    assert all(item.elapsed_ms >= 0 for item in receipt.measurements)
