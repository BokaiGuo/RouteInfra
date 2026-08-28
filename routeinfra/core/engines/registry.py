# SPDX-License-Identifier: Apache-2.0
"""
引擎注册表。
"""

from __future__ import annotations

from typing import Dict, Optional, Type

from .base import EngineAdapter


class EngineRegistry:
    def __init__(self) -> None:
        self._registry: Dict[str, Type[EngineAdapter]] = {}

    def register(self, name: str, cls: Type[EngineAdapter]) -> None:
        key = name.lower()
        if key in self._registry:
            raise ValueError(f"引擎 '{name}' 已注册")
        self._registry[key] = cls

    def get(self, name: str) -> Type[EngineAdapter]:
        key = name.lower()
        if key not in self._registry:
            raise KeyError(f"未找到名为 '{name}' 的引擎适配器")
        return self._registry[key]

    def has(self, name: str) -> bool:
        return name.lower() in self._registry


ENGINE_REGISTRY = EngineRegistry()


def register_engine(name: str):
    def decorator(cls: Type[EngineAdapter]):
        ENGINE_REGISTRY.register(name, cls)
        return cls

    return decorator


def get_engine_class(name: str) -> Optional[Type[EngineAdapter]]:
    try:
        return ENGINE_REGISTRY.get(name)
    except KeyError:
        return None
