# SPDX-License-Identifier: Apache-2.0
"""图优化后端基类及发现。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, List, Optional


class GraphBackend(ABC):
    """图优化后端抽象。"""

    name: str = "base"

    @abstractmethod
    def optimize(self, model: Any, **kwargs: Any) -> Any:
        """对模型应用优化，返回优化后的模型/会话。"""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """是否可用（依赖已安装）。"""
        ...


def get_available_backends() -> List[str]:
    """返回当前可用的优化后端列表。"""
    backends: List[str] = []
    try:
        from .onnxruntime_backend import ONNXRuntimeBackend

        if ONNXRuntimeBackend().is_available():
            backends.append("onnxruntime")
    except ImportError:
        pass
    try:
        from .openvino_backend import OpenVINOBackend

        if OpenVINOBackend().is_available():
            backends.append("openvino")
    except ImportError:
        pass
    try:
        from .tvm_backend import TVMBackend

        if TVMBackend().is_available():
            backends.append("tvm")
    except ImportError:
        pass
    return backends
