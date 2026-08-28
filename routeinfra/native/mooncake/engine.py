# SPDX-License-Identifier: Apache-2.0
"""
Mooncake 原生模块 - 统一入口，复用 core/engines/mooncake。

避免重复注册，native/mooncake 仅作为文档与扩展入口。
"""

from __future__ import annotations

from routeinfra.core.engines.mooncake import MooncakeNativeEngine

__all__ = ["MooncakeNativeEngine"]
