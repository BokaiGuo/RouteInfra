# SPDX-License-Identifier: Apache-2.0
"""
核心引擎适配层。

本目录收敛所有推理引擎的统一接口与注册表，供 CLI、
tests、tools 以及外部适配器复用。
"""

from .base import EngineRunConfig, EngineRunResult, EngineAdapter
from .registry import EngineRegistry, ENGINE_REGISTRY, register_engine, get_engine_class

# 注册内置引擎（全部自实现，不依赖 vllm/sglang）
from . import baseline as _baseline  # noqa: F401
from . import fusion_infer as _fusion_infer  # noqa: F401
from . import vllm_flexkv as _vllm_flexkv  # noqa: F401
from . import sglang_compat as _sglang_compat  # noqa: F401
from . import native_vllm as _native_vllm  # noqa: F401
from . import mooncake as _mooncake  # noqa: F401
from . import sglang_native as _sglang_native  # noqa: F401
from . import ollama as _ollama  # noqa: F401

__all__ = [
    "EngineRunConfig",
    "EngineRunResult",
    "EngineAdapter",
    "EngineRegistry",
    "ENGINE_REGISTRY",
    "register_engine",
    "get_engine_class",
]
