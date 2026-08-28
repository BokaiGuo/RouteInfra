# SPDX-License-Identifier: Apache-2.0
"""Hotspot kernel registry and evidence-producing autotuner."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence
from uuid import uuid4

import torch

from routeinfra.contracts import CapabilityState


KernelFunction = Callable[..., Any]


def torch_rms_norm(hidden: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    normalized = hidden * torch.rsqrt(hidden.float().pow(2).mean(-1, keepdim=True) + eps)
    return normalized.to(hidden.dtype) * weight


def torch_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.silu(gate) * up


def torch_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    def rotate_half(value: torch.Tensor) -> torch.Tensor:
        first, second = value.chunk(2, dim=-1)
        return torch.cat((-second, first), dim=-1)

    return query * cos + rotate_half(query) * sin, key * cos + rotate_half(key) * sin


try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - depends on optional runtime
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _triton_rms_norm_kernel(x, weight, output, width: tl.constexpr, eps: tl.constexpr, block: tl.constexpr):
        row = tl.program_id(0)
        offsets = tl.arange(0, block)
        mask = offsets < width
        values = tl.load(x + row * width + offsets, mask=mask, other=0.0).to(tl.float32)
        variance = tl.sum(values * values, axis=0) / width
        normalized = values * tl.rsqrt(variance + eps)
        scales = tl.load(weight + offsets, mask=mask, other=0.0)
        tl.store(output + row * width + offsets, normalized * scales, mask=mask)


def triton_rms_norm(hidden: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    if triton is None or not hidden.is_cuda:
        raise RuntimeError("Triton RMSNorm requires Triton and CUDA")
    contiguous = hidden.contiguous()
    width = contiguous.shape[-1]
    output = torch.empty_like(contiguous)
    rows = contiguous.numel() // width
    block = triton.next_power_of_2(width)
    _triton_rms_norm_kernel[(rows,)](contiguous, weight.contiguous(), output, width, eps, block)
    return output


@dataclass(frozen=True)
class KernelVariant:
    operator: str
    name: str
    backend: str
    state: CapabilityState
    implementation: KernelFunction
    devices: frozenset[str]
    dtypes: frozenset[str]

    def supports(self, device: str, dtype: str) -> bool:
        return device in self.devices and dtype in self.dtypes


class KernelRegistry:
    def __init__(self) -> None:
        self._variants: dict[str, list[KernelVariant]] = {}

    def register(
        self,
        *,
        operator: str,
        name: str,
        backend: str,
        state: CapabilityState,
        implementation: KernelFunction,
        devices: set[str],
        dtypes: set[str],
    ) -> KernelVariant:
        variants = self._variants.setdefault(operator, [])
        if any(item.name == name for item in variants):
            raise ValueError(f"kernel variant already registered: {operator}/{name}")
        variant = KernelVariant(
            operator=operator,
            name=name,
            backend=backend,
            state=state,
            implementation=implementation,
            devices=frozenset(devices),
            dtypes=frozenset(dtypes),
        )
        variants.append(variant)
        return variant

    def candidates(
        self,
        operator: str,
        *,
        device: str,
        dtype: str,
        include_experimental: bool = False,
    ) -> list[KernelVariant]:
        allowed = {CapabilityState.VERIFIED}
        if include_experimental:
            allowed.add(CapabilityState.EXPERIMENTAL)
        return [
            item
            for item in self._variants.get(operator, ())
            if item.state in allowed and item.supports(device, dtype)
        ]

    def select(self, operator: str, *, device: str, dtype: str) -> KernelVariant:
        candidates = self.candidates(operator, device=device, dtype=dtype)
        if not candidates:
            raise KeyError(f"no verified kernel for {operator} on {device}/{dtype}")
        return candidates[0]


@dataclass(frozen=True)
class KernelMeasurement:
    variant: str
    backend: str
    state: CapabilityState
    elapsed_ms: float
    numerically_valid: bool
    detail: str = ""


@dataclass(frozen=True)
class KernelTuningReceipt:
    receipt_id: str
    operator: str
    device: str
    dtype: str
    selected_variant: str
    measurements: tuple[KernelMeasurement, ...]


class KernelAutotuner:
    def __init__(self, registry: KernelRegistry) -> None:
        self.registry = registry

    @staticmethod
    def _sync(args: Sequence[Any]) -> None:
        if any(isinstance(item, torch.Tensor) and item.is_cuda for item in args):
            torch.cuda.synchronize()

    def tune(
        self,
        operator: str,
        args: Sequence[Any],
        *,
        device: str,
        dtype: str,
        repetitions: int = 10,
        include_experimental: bool = False,
        rtol: float = 1e-4,
        atol: float = 1e-5,
    ) -> KernelTuningReceipt:
        variants = self.registry.candidates(
            operator,
            device=device,
            dtype=dtype,
            include_experimental=include_experimental,
        )
        reference_variant = next(
            (item for item in variants if item.state is CapabilityState.VERIFIED), None
        )
        if reference_variant is None:
            raise RuntimeError("autotune requires a verified reference kernel")
        reference = reference_variant.implementation(*args)
        measurements: list[KernelMeasurement] = []
        for variant in variants:
            try:
                output = variant.implementation(*args)
                if isinstance(reference, tuple):
                    valid = isinstance(output, tuple) and len(output) == len(reference) and all(
                        torch.allclose(left, right, rtol=rtol, atol=atol)
                        for left, right in zip(output, reference)
                    )
                else:
                    valid = torch.allclose(output, reference, rtol=rtol, atol=atol)
                self._sync(args)
                started = time.perf_counter()
                for _ in range(max(1, repetitions)):
                    variant.implementation(*args)
                self._sync(args)
                elapsed_ms = (time.perf_counter() - started) * 1000.0 / max(1, repetitions)
                detail = "" if valid else "output failed numerical equivalence"
            except Exception as exc:
                valid = False
                elapsed_ms = 0.0
                detail = f"{type(exc).__name__}: {exc}"
            measurements.append(
                KernelMeasurement(
                    variant=variant.name,
                    backend=variant.backend,
                    state=variant.state,
                    elapsed_ms=elapsed_ms,
                    numerically_valid=valid,
                    detail=detail,
                )
            )
        valid_measurements = [item for item in measurements if item.numerically_valid]
        if not valid_measurements:
            raise RuntimeError("no numerically valid kernel candidate")
        selected = min(valid_measurements, key=lambda item: item.elapsed_ms)
        return KernelTuningReceipt(
            receipt_id=f"kernel-{uuid4().hex}",
            operator=operator,
            device=device,
            dtype=dtype,
            selected_variant=selected.variant,
            measurements=tuple(measurements),
        )


def builtin_kernel_registry() -> KernelRegistry:
    registry = KernelRegistry()
    common_dtypes = {"float16", "bfloat16", "float32"}
    registry.register(
        operator="rms_norm",
        name="torch_rms_norm",
        backend="torch",
        state=CapabilityState.VERIFIED,
        implementation=torch_rms_norm,
        devices={"cpu", "cuda"},
        dtypes=common_dtypes,
    )
    registry.register(
        operator="swiglu",
        name="torch_swiglu",
        backend="torch",
        state=CapabilityState.VERIFIED,
        implementation=torch_swiglu,
        devices={"cpu", "cuda"},
        dtypes=common_dtypes,
    )
    registry.register(
        operator="rope",
        name="torch_rope",
        backend="torch",
        state=CapabilityState.VERIFIED,
        implementation=torch_rope,
        devices={"cpu", "cuda"},
        dtypes=common_dtypes,
    )
    if triton is not None:
        registry.register(
            operator="rms_norm",
            name="triton_rms_norm",
            backend="triton",
            state=CapabilityState.EXPERIMENTAL,
            implementation=triton_rms_norm,
            devices={"cuda"},
            dtypes=common_dtypes,
        )
    return registry
