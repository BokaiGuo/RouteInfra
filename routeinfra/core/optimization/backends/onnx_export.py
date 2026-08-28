# SPDX-License-Identifier: Apache-2.0
"""
ONNX 导出与推理（可选）。

使用方式：pip install onnx onnxruntime
导出后可用 onnxruntime 推理，或作为 torch.compile 后端。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import torch


def export_to_onnx(
    model: torch.nn.Module,
    output_path: str | Path,
    sample_input_ids: Optional[torch.Tensor] = None,
    seq_len: int = 128,
    batch_size: int = 1,
    opset_version: int = 17,
    **kwargs: Any,
) -> Path:
    """
    将 HF  causal LM 导出为 ONNX。

    Args:
        model: 模型
        output_path: 输出路径
        sample_input_ids: 示例 input_ids，None 则创建 dummy
        seq_len: 序列长度
        batch_size: batch 大小
        opset_version: ONNX opset
    """
    try:
        from transformers.utils import get_export_config_for_model
    except ImportError:
        get_export_config_for_model = None

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if sample_input_ids is None:
        sample_input_ids = torch.randint(0, 32000, (batch_size, seq_len))

    with torch.no_grad():
        torch.onnx.export(
            model,
            (sample_input_ids,),
            str(path),
            input_names=["input_ids"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "sequence"},
                "logits": {0: "batch", 1: "sequence"},
            },
            opset_version=opset_version,
            **kwargs,
        )
    return path


def load_onnx_session(onnx_path: str | Path, providers: Optional[list] = None):
    """加载 ONNX Runtime 会话。"""
    try:
        import onnxruntime as ort
    except ImportError as e:
        raise ImportError("需要安装 onnxruntime: pip install onnxruntime-gpu") from e

    if providers is None:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ort.InferenceSession(str(onnx_path), providers=providers)
