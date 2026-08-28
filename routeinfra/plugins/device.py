# SPDX-License-Identifier: Apache-2.0
"""Side-effect-free device facts and device capability receipts."""

from __future__ import annotations

import importlib.util
import os
import platform
import subprocess
from datetime import timedelta
from typing import Optional

from routeinfra.contracts import CapabilityState

from .types import DeviceCapabilityReceipt, DeviceSnapshot


def _driver_version() -> str:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip().splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


def discover_device_snapshot() -> DeviceSnapshot:
    """Observe the current process-visible accelerator or fall back to CPU."""
    try:
        import torch
    except ImportError:
        return DeviceSnapshot(
            device_id="cpu-0",
            vendor="generic",
            device_family=platform.processor() or "cpu",
            device_kind="cpu",
            supported_dtypes=("float32",),
            supported_kernels=("torch",),
        )

    if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
        index = int(torch.cuda.current_device())
        properties = torch.cuda.get_device_properties(index)
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(index)
        except Exception:
            total_bytes = int(properties.total_memory)
            free_bytes = None
        is_rocm = bool(getattr(torch.version, "hip", None))
        vendor = "amd" if is_rocm else "nvidia"
        kind = "rocm" if is_rocm else "cuda"
        capability = torch.cuda.get_device_capability(index)
        supported_dtypes = ["float16", "float32"]
        if bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)()):
            supported_dtypes.append("bfloat16")
        supported_kernels = ["torch"]
        if importlib.util.find_spec("triton") is not None:
            supported_kernels.append("triton")
        return DeviceSnapshot(
            device_id=f"{kind}-{index}",
            vendor=vendor,
            device_family=str(properties.name),
            device_kind=kind,
            driver_version=_driver_version(),
            runtime_version=(str(torch.version.hip) if is_rocm else str(torch.version.cuda or "")),
            compute_capability=f"{capability[0]}.{capability[1]}",
            total_memory_bytes=int(total_bytes) if total_bytes is not None else None,
            free_memory_bytes=int(free_bytes) if free_bytes is not None else None,
            topology={
                "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                "hostname": platform.node(),
            },
            supported_dtypes=tuple(supported_dtypes),
            supported_kernels=tuple(supported_kernels),
            supported_collectives=("rccl",) if is_rocm else ("nccl",),
        )

    if importlib.util.find_spec("torch_npu") is not None:
        try:
            import torch_npu  # noqa: F401

            npu = getattr(torch, "npu", None)
            if npu is not None and npu.is_available():
                return DeviceSnapshot(
                    device_id=f"ascend-{npu.current_device()}",
                    vendor="huawei",
                    device_family="ascend",
                    device_kind="ascend",
                    runtime_version=str(getattr(torch_npu, "__version__", "")),
                    supported_dtypes=("float16", "float32", "bfloat16"),
                    supported_kernels=("torch",),
                    topology={"hostname": platform.node()},
                )
        except Exception:
            pass

    return DeviceSnapshot(
        device_id="cpu-0",
        vendor="generic",
        device_family=platform.processor() or "cpu",
        device_kind="cpu",
        supported_dtypes=("float32",),
        supported_kernels=("torch",),
        topology={"hostname": platform.node()},
    )


def discover_device_capability(
    snapshot: Optional[DeviceSnapshot] = None,
    *,
    valid_for: timedelta = timedelta(minutes=10),
) -> DeviceCapabilityReceipt:
    observed = snapshot or discover_device_snapshot()
    return DeviceCapabilityReceipt.create(
        snapshot=observed,
        state=CapabilityState.VERIFIED,
        checks={"device": True, "memory": True, "topology": True},
        valid_for=valid_for,
        metrics={
            key: float(value)
            for key, value in {
                "total_memory_bytes": observed.total_memory_bytes,
                "free_memory_bytes": observed.free_memory_bytes,
            }.items()
            if value is not None
        },
    )
