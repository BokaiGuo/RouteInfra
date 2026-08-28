# SPDX-License-Identifier: Apache-2.0
"""
FusionInfer 张量传输（参考 vLLM/SGLang pin_memory、non_blocking）。

CPU→GPU 传输优化。
"""

from __future__ import annotations

from typing import Any, Union

import torch


def prepare_inputs_for_device(
    inputs: Union[torch.Tensor, dict, Any],
    device: Union[str, torch.device],
    *,
    pin_memory: bool = True,
    non_blocking: bool = True,
) -> Any:
    """
    将 tokenizer 输出移至 device，可选 pin_memory 加速。

    Args:
        inputs: tokenizer 返回的 dict 或 tensor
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
    if hasattr(inputs, "items") and hasattr(inputs, "keys"):
        out = {}
        for k, v in inputs.items():
            out[k] = _prepare(v)
        return out
    if isinstance(inputs, (list, tuple)):
        return type(inputs)(_prepare(x) if isinstance(x, torch.Tensor) else x for x in inputs)
    return inputs
