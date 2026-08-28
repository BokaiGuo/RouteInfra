# SPDX-License-Identifier: Apache-2.0
"""Apache TVM 图优化后端。"""

from __future__ import annotations

from typing import Any

from .base import GraphBackend


class TVMBackend(GraphBackend):
    """TVM 后端。需安装 apache-tvm。"""

    name = "tvm"

    def is_available(self) -> bool:
        try:
            import tvm  # noqa: F401
            return True
        except ImportError:
            return False

    def optimize(self, model: Any, **kwargs: Any) -> Any:
        """用 TVM 编译优化模型。"""
        if not self.is_available():
            raise RuntimeError("tvm 未安装，请运行: pip install apache-tvm")
        raise NotImplementedError(
            "TVM 推理需将模型转换为 Relay 并编译，"
            "详见: https://tvm.apache.org/"
        )
