# SPDX-License-Identifier: Apache-2.0
"""
SGLang 风格引擎 - 自实现，不依赖 sglang 包。

提供 sglang 兼容的引擎名称与接口，内部使用 FusionInfer 实现。
"""

from __future__ import annotations

from .fusion_infer import FusionInferEngine
from .registry import register_engine


@register_engine("sglang_compat")
class SGLangCompatEngine(FusionInferEngine):
    """SGLang 风格引擎，自实现推理逻辑，不依赖 sglang 包。"""

    engine_name = "sglang_compat"
