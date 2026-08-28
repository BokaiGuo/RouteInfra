# SPDX-License-Identifier: Apache-2.0
"""
运行时调优（参考 vLLM/LightLLM 的 CUDA 优化）。

在引擎 setup 时调用，优化 CUDA 后端。
"""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)


def apply_inference_runtime_tuning(
    allow_tf32: bool = True,
    float32_matmul_precision: Optional[str] = "high",
    cudnn_benchmark: bool = False,
) -> None:
    """
    应用推理运行时优化。

    Args:
        allow_tf32: 允许 TF32（Ampere+ GPU），加速 float32 matmul
        float32_matmul_precision: high | medium | highest，控制 matmul 精度-速度权衡
        cudnn_benchmark: cuDNN 自动寻找最优卷积算法（LLM 中卷积少，通常不启用）
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return
        if allow_tf32 and hasattr(torch.backends.cuda.matmul, "allow_tf32"):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        if float32_matmul_precision and hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision(float32_matmul_precision)
        if cudnn_benchmark:
            torch.backends.cudnn.benchmark = True
    except Exception as e:
        logger.debug("Runtime tuning 部分失败: %s", e)
