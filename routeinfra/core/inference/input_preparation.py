# SPDX-License-Identifier: Apache-2.0
"""
输入准备优化（参考 vLLM 的 Tensor 预取、pin_memory 传输）。

在 CPU→GPU 传输前 pin memory，加速 DMA 传输并与计算重叠。
"""

from __future__ import annotations

from typing import Any, Dict, Union

import torch


def prepare_inputs_for_device(
    inputs: Union[torch.Tensor, Dict[str, torch.Tensor], Any],
    device: Union[str, torch.device],
    *,
    pin_memory: bool = True,
    non_blocking: bool = True,
) -> Any:
    """
    将 tokenizer 输出移至 device，可选 pin_memory 加速传输。

    vLLM 风格：对 CPU 张量先 pin_memory，再 non_blocking to(device)。
    当 batch 较小时收益有限，大 batch 或频繁传输时有效。

    Args:
        inputs: tokenizer 返回的 dict 或单个 tensor
        device: 目标设备
        pin_memory: 对 CPU tensor 先 pin（仅 CUDA 有效）
        non_blocking: 异步传输
    """
    target = torch.device(device) if isinstance(device, str) else device
    use_pin = pin_memory and target.type == "cuda"

    def _prepare(t: Any) -> Any:
        if not isinstance(t, torch.Tensor):
            return t
        if t.device.type == "cpu" and use_pin:
            t = t.pin_memory()
        return t.to(target, non_blocking=non_blocking)

    if isinstance(inputs, torch.Tensor):
        return _prepare(inputs)
    # BatchEncoding 等非 dict 但有 items() 的映射类型
    if hasattr(inputs, "items") and hasattr(inputs, "keys"):
        plain = {k: v for k, v in inputs.items()}
        out = {}
        for k, v in plain.items():
            out[k] = _prepare(v)
        return out
    if isinstance(inputs, (list, tuple)):
        return type(inputs)(_prepare(x) if isinstance(x, torch.Tensor) else x for x in inputs)
    return inputs
