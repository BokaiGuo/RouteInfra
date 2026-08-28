# SPDX-License-Identifier: Apache-2.0
"""
Tokenization 优化（参考 SGLang 批量编码、LightLLM 异步 tokenize）。

- 批量 tokenize 减少 Python 调用
- padding_side 控制（右 padding 利于 prefill）
- 批量 decode
"""

from __future__ import annotations

from typing import Any, List, Optional, Union

import torch


def batch_tokenize(
    tokenizer: Any,
    texts: List[str],
    device: Optional[Union[str, torch.device]] = None,
    padding: bool = True,
    truncation: bool = True,
    max_length: Optional[int] = None,
    return_tensors: str = "pt",
) -> Any:
    """
    批量 tokenize，返回编码结果。

    单条时也走批量路径，便于统一。
    """
    if not texts:
        return {}
    enc = tokenizer(
        texts,
        return_tensors=return_tensors,
        padding=padding,
        truncation=truncation,
        max_length=max_length,
        return_attention_mask=True,
    )
    if device is not None:
        from routeinfra.core.inference.transfer import to_device
        enc = to_device(enc, device)
    return enc


def batch_decode(
    tokenizer: Any,
    token_ids_list: List[torch.Tensor],
    skip_special_tokens: bool = True,
    clean_up_tokenization_spaces: bool = True,
) -> List[str]:
    """
    批量 decode（参考 vLLM 批量化输出）。

    token_ids_list: 每个元素为 1D LongTensor
    """
    if not token_ids_list:
        return []
    if len(token_ids_list) == 1:
        return [tokenizer.decode(
            token_ids_list[0].tolist(),
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
        )]
    return [
        tokenizer.decode(
            ids.tolist(),
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
        )
        for ids in token_ids_list
    ]
