# SPDX-License-Identifier: Apache-2.0
"""
张量传输优化（参考 LightLLM 异步传输、vLLM 重叠计算）。

non_blocking=True 实现 CPU→GPU 异步传输，可与计算重叠。
"""

from __future__ import annotations

from typing import Any, Union

import torch


def to_device(
    tensor: Union[torch.Tensor, Any],
    device: Union[str, torch.device],
    non_blocking: bool = True,
) -> Any:
    """
    将 tensor 或 tensor 容器移至 device，支持非阻塞传输。

    Args:
        tensor: 张量或包含张量的 dict/batch
        device: 目标设备
        non_blocking: 异步传输（仅 CPU→GPU 有效）
    """
    if isinstance(tensor, torch.Tensor):
        return tensor.to(device, non_blocking=non_blocking)
    if isinstance(tensor, dict):
        return {k: to_device(v, device, non_blocking) for k, v in tensor.items()}
    if isinstance(tensor, (list, tuple)):
        return type(tensor)(to_device(t, device, non_blocking) for t in tensor)
    return tensor
