# SPDX-License-Identifier: Apache-2.0
"""
FusionInfer 运行时调优（参考 vLLM/SGLang CUDA 优化）。

在引擎初始化时调用，优化 CUDA 后端。
"""

from __future__ import annotations


def apply_runtime_tuning(
    allow_tf32: bool = True,
    float32_matmul_precision: str | None = "high",
    cudnn_benchmark: bool = False,
) -> None:
    """
    应用推理运行时优化。

    Args:
        allow_tf32: 允许 TF32（Ampere+ GPU），加速 float32 matmul
        float32_matmul_precision: high | medium | highest
        cudnn_benchmark: cuDNN 自动寻找最优算法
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
    except Exception:
        pass
