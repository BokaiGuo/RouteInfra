# SPDX-License-Identifier: Apache-2.0
"""测试 inference 优化模块。"""
from __future__ import annotations

import pytest


def test_runtime_tuning_runs():
    """apply_inference_runtime_tuning 可正常执行（无 CUDA 时静默跳过）。"""
    from routeinfra.core.inference import apply_inference_runtime_tuning
    apply_inference_runtime_tuning()


def test_to_device():
    """to_device 支持 dict 和 tensor。"""
    from routeinfra.core.inference import to_device
    import torch

    t = torch.randn(2, 3)
    out = to_device(t, "cpu")
    assert out.device.type == "cpu"

    d = {"input_ids": torch.randn(2, 4), "attention_mask": torch.ones(2, 4)}
    out_d = to_device(d, "cpu")
    assert out_d["input_ids"].device.type == "cpu"
    assert out_d["attention_mask"].device.type == "cpu"
