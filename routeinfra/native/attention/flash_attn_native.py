# SPDX-License-Identifier: Apache-2.0
"""
Flash Attention 原生 PyTorch 实现。

基于 tiling + recomputation 的精确注意力，不依赖 flash-attn 包。
内存友好（不物化 N×N 矩阵），适合长序列。
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def flash_attention_forward(
    q: torch.Tensor,  # [batch, num_heads, seq_q, head_dim]
    k: torch.Tensor,  # [batch, num_heads, seq_k, head_dim]
    v: torch.Tensor,  # [batch, num_heads, seq_k, head_dim]
    causal_mask: bool = True,
    dropout_p: float = 0.0,
    scale: Optional[float] = None,
    training: bool = False,
) -> torch.Tensor:
    """
    Flash Attention 原生实现：分块计算 + 在线 softmax。

    Args:
        q, k, v: 标准 attention 输入
        causal_mask: 是否因果掩码
        dropout_p: dropout 概率
        scale: 缩放因子，默认 head_dim^{-0.5}

    Returns:
        output: [batch, num_heads, seq_q, head_dim]
    """
    batch, num_heads, seq_q, head_dim = q.shape
    seq_k = k.shape[2]
    if seq_q == 0 or seq_k == 0:
        return torch.zeros_like(q)
    scale = scale or (1.0 / math.sqrt(head_dim))

    # 块大小：尽量让块 fit 在 SRAM（此处用较小值保证兼容性）
    block_q = min(128, seq_q)
    block_kv = min(128, seq_k)

    o = torch.zeros_like(q)
    l = torch.zeros(batch, num_heads, seq_q, 1, device=q.device, dtype=q.dtype)
    m = torch.full(
        (batch, num_heads, seq_q, 1),
        float("-inf"),
        device=q.device,
        dtype=q.dtype,
    )

    for i in range(0, seq_q, block_q):
        q_blk = q[:, :, i : i + block_q, :]
        o_blk = o[:, :, i : i + block_q, :].clone()
        l_blk = l[:, :, i : i + block_q, :].clone()
        m_blk = m[:, :, i : i + block_q, :].clone()

        for j in range(0, seq_k, block_kv):
            k_blk = k[:, :, j : j + block_kv, :]
            v_blk = v[:, :, j : j + block_kv, :]

            # S = Q @ K^T * scale
            s = torch.matmul(q_blk, k_blk.transpose(-2, -1)) * scale

            if causal_mask:
                q_start = i
                kv_start = j
                # causal: query pos i 只能 attend 到 key pos <= i
                q_pos = torch.arange(q_start, q_start + q_blk.shape[2], device=q.device)[:, None]
                kv_pos = torch.arange(kv_start, kv_start + k_blk.shape[2], device=q.device)[None, :]
                mask = q_pos >= kv_pos
                s = s.masked_fill(~mask, float("-inf"))

            # 在线 softmax 更新
            m_new = torch.maximum(m_blk, s.max(dim=-1, keepdim=True).values)
            p = torch.exp(s - m_new)
            if dropout_p > 0 and training:
                p = F.dropout(p, p=dropout_p)
            o_blk = o_blk * torch.exp(m_blk - m_new) + torch.matmul(p, v_blk)
            l_blk = l_blk * torch.exp(m_blk - m_new) + p.sum(dim=-1, keepdim=True)
            m_blk = m_new

        o[:, :, i : i + block_q, :] = o_blk / l_blk
        l[:, :, i : i + block_q, :] = l_blk
        m[:, :, i : i + block_q, :] = m_blk

    return o


class FlashAttentionNative(nn.Module):
    """
    原生 Flash Attention 模块，可替换标准 attention。
    """

    def __init__(self, causal: bool = True, dropout: float = 0.0) -> None:
        super().__init__()
        self.causal = causal
        self.dropout = dropout

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: Optional[float] = None,
    ) -> torch.Tensor:
        return flash_attention_forward(
            q, k, v,
            causal_mask=self.causal,
            dropout_p=self.dropout if self.training else 0.0,
            scale=scale,
            training=self.training,
        )


def is_flash_attention_native_available() -> bool:
    """原生实现始终可用（纯 PyTorch）。"""
    return True
