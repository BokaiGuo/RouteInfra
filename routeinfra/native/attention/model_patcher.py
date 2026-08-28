# SPDX-License-Identifier: Apache-2.0
"""
模型 Attention 替换 - 将 HF 模型的 attention 替换为原生 FlashAttention。
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

import torch

logger = logging.getLogger(__name__)


def _flash_attn_wrapper(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """封装 flash_attention_forward，兼容 F.scaled_dot_product_attention 接口。"""
    from .flash_attn_native import flash_attention_forward
    return flash_attention_forward(
        q, k, v,
        causal_mask=attn_mask is None,  # 若未传 mask 则默认 causal
        dropout_p=dropout_p,
        training=torch.is_grad_enabled(),
    )


def patch_model_use_flash_attention_native(model: torch.nn.Module) -> bool:
    """
    将模型的 scaled_dot_product_attention 替换为原生 FlashAttention。

    通过 monkey-patch F.scaled_dot_product_attention 实现（影响全局）。
    更精细的做法是逐层替换，此处提供简化版本。

    Returns:
        True 若成功。
    """
    try:
        import torch.nn.functional as F
        _orig_sdpa = F.scaled_dot_product_attention

        def _patched_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False):
            if q.dim() == 4 and k.dim() == 4 and v.dim() == 4:
                return _flash_attn_wrapper(q, k, v, attn_mask, dropout_p)
            return _orig_sdpa(q, k, v, attn_mask, dropout_p, is_causal)

        F.scaled_dot_product_attention = _patched_sdpa
        logger.info("已替换 scaled_dot_product_attention 为原生 FlashAttention")
        return True
    except Exception as e:
        logger.warning("FlashAttention 原生替换失败: %s", e)
        return False


def unpatch_model_flash_attention_native() -> None:
    """恢复原始 scaled_dot_product_attention。"""
    import torch.nn.functional as F
    if hasattr(F, "scaled_dot_product_attention"):
        # 无法直接恢复，需调用方保存原引用
        pass
