# SPDX-License-Identifier: Apache-2.0
"""OpenVINO 图优化后端。"""

from __future__ import annotations

from typing import Any

from .base import GraphBackend


class OpenVINOBackend(GraphBackend):
    """OpenVINO 后端。需安装 openvino。"""

    name = "openvino"

    def is_available(self) -> bool:
        try:
            import openvino  # noqa: F401
            return True
        except ImportError:
            return False

    def optimize(self, model: Any, **kwargs: Any) -> Any:
        """将模型转换为 OpenVINO IR 并优化。"""
        if not self.is_available():
            raise RuntimeError("openvino 未安装，请运行: pip install openvino")
        raise NotImplementedError(
            "OpenVINO 推理需将模型导出为 IR 格式，"
            "详见: https://docs.openvino.ai/"
        )
