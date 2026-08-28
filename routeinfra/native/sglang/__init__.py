# SPDX-License-Identifier: Apache-2.0
"""
SGLang 原生模块 - 与 vLLM 互补，追求性能最大化。

SGLang RadixAttention：token 级 RadixTree、partial prefix 匹配
vLLM PagedAttention：block 级、length_asc 减少 padding
"""

from routeinfra.core.engines.sglang_native import SGLangNativeEngine

__all__ = ["SGLangNativeEngine"]
