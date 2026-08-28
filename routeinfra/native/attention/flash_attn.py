# SPDX-License-Identifier: Apache-2.0
"""
FlashAttention 原生集成。

优先使用 flash-attn 包（含 FlashAttention-2 等实现），
在 CUDA 上提供比 SDPA 更优的显存与速度。
"""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)


def is_flash_attention_available() -> bool:
    """检测 flash-attn 是否可用。"""
    try:
        import flash_attn
        return True
    except ImportError:
        return False


def resolve_flash_attention(
    preference: str = "auto",
    device: str = "cuda",
) -> Optional[str]:
    """
    解析注意力实现。

    Args:
        preference: "auto" | "flash_attention_2" | "sdpa" | "eager"
        device: 设备

    Returns:
        "flash_attention_2" | "sdpa" | "eager" | None（使用模型默认）
    """
    if preference == "flash_attention_2":
        if is_flash_attention_available():
            return "flash_attention_2"
        logger.warning("flash_attention_2 请求但未安装 flash-attn，回退到 sdpa")
        return "sdpa"
    if preference == "auto" and device == "cuda":
        if is_flash_attention_available():
            return "flash_attention_2"
        return "sdpa"
    if preference in ("sdpa", "eager"):
        return preference
    return "sdpa"
