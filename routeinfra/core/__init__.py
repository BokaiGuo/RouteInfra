# SPDX-License-Identifier: Apache-2.0
"""
AI_test core library.

该包用于逐步承载重构后的公共逻辑，包括：

- 配置加载与合并 (`core.config`)
- 数据与请求构造 (`core.data`)
- 指标收集与结果写入 (`core.metrics`)
- 日志与错误处理 (`core.logging`, `core.errors`)

在 P2 阶段，我们仅提供初步骨架，使现有脚本能够逐步迁移至 core 层。
"""

from . import config, data, metrics, engines, logging, errors, observability, presets, runtime_metrics

__all__ = [
    "config",
    "data",
    "metrics",
    "engines",
    "logging",
    "errors",
    "observability",
    "presets",
    "runtime_metrics",
]
