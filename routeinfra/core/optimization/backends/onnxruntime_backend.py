# SPDX-License-Identifier: Apache-2.0
"""ONNX Runtime 图优化后端。"""

from __future__ import annotations

from typing import Any

from .base import GraphBackend


class ONNXRuntimeBackend(GraphBackend):
    """ONNX Runtime 后端。需安装 onnx onnxruntime-gpu。"""

    name = "onnxruntime"

    def is_available(self) -> bool:
        try:
            import onnxruntime  # noqa: F401
            return True
        except ImportError:
            return False

    def optimize(self, model: Any, **kwargs: Any) -> Any:
        """将 PyTorch 模型导出为 ONNX 并用 ORT 优化。"""
        if not self.is_available():
            raise RuntimeError("onnxruntime 未安装，请运行: pip install onnx onnxruntime-gpu")
        # 占位：实际需 model export + ort Session
        raise NotImplementedError(
            "ONNX Runtime 推理需先将模型导出为 ONNX，"
            "详见: https://huggingface.co/docs/optimum/onnxruntime/usage_guides/models"
        )
