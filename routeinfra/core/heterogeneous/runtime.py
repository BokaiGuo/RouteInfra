# SPDX-License-Identifier: Apache-2.0
"""
异构计算运行时调优 - CPU/GPU 协同优化。

- CUDA 后端：TF32、matmul precision
- 可选：CPU 线程亲和性（tokenize worker 绑定到特定核）
"""

from __future__ import annotations

import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)


def apply_heterogeneous_runtime_tuning(
    tokenize_worker_affinity: Optional[list] = None,
    apply_gpu_tuning: bool = False,
) -> None:
    """
    应用异构计算运行时优化。

    GPU 调优（TF32 等）通常由 core.inference.apply_inference_runtime_tuning 完成，
    此处仅处理异构特有项（如 CPU 亲和性）。若 apply_gpu_tuning=True 则同时执行 GPU 调优。

    Args:
        tokenize_worker_affinity: CPU 核 ID 列表，用于绑定 tokenize 线程
        apply_gpu_tuning: 是否同时执行 GPU 后端调优
    """
    if apply_gpu_tuning:
        try:
            from routeinfra.core.inference import apply_inference_runtime_tuning
            apply_inference_runtime_tuning()
        except ImportError:
            pass
    if tokenize_worker_affinity:
        _set_worker_affinity_env(tokenize_worker_affinity)


def _set_worker_affinity_env(cpu_ids: list) -> None:
    """通过环境变量提示 tokenize 线程池使用指定 CPU 核（需线程池支持）。"""
    try:
        import threading
        if hasattr(threading, "current_thread"):
            pass
        os.environ["OMP_PLACES"] = "{" + ",".join(str(c) for c in cpu_ids) + "}"
    except Exception:
        pass
