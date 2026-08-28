# SPDX-License-Identifier: Apache-2.0
"""
多线程批量 tokenization（P0 异构计算：充分利用 CPU）。

将 prompts 分块，每块在子线程中 tokenize，主线程合并并 pad。
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, List, Optional

import torch


def batch_tokenize_parallel(
    tokenizer: Any,
    prompts: List[str],
    max_workers: int = 1,
    padding: bool = True,
    truncation: bool = True,
    return_tensors: str = "pt",
    **kwargs: Any,
) -> Any:
    """
    多线程批量 tokenize。

    将 prompts 分块，每块在子线程中 tokenize（padding=False），
    主线程合并并 pad 到统一长度，返回与 tokenizer(prompts, ...) 相同结构。

    Args:
        tokenizer: HuggingFace tokenizer
        prompts: prompt 列表
        max_workers: 并行线程数，<=1 时退化为 tokenizer(prompts, ...)
        padding: 是否 pad
        truncation: 是否 truncate
        return_tensors: "pt" | "np" | None
        **kwargs: 透传给 tokenizer

    Returns:
        BatchEncoding，与 tokenizer(prompts, ...) 结构一致
    """
    if max_workers <= 1 or len(prompts) <= 1:
        return tokenizer(
            prompts,
            padding=padding,
            truncation=truncation,
            return_tensors=return_tensors,
            **kwargs,
        )

    n = min(max_workers, len(prompts))
    chunk_size = max(1, (len(prompts) + n - 1) // n)
    chunks = [prompts[i : i + chunk_size] for i in range(0, len(prompts), chunk_size)]

    def _tokenize_chunk(chunk: List[str]) -> Any:
        return tokenizer(
            chunk,
            padding=False,
            truncation=truncation,
            return_tensors=None,
            **kwargs,
        )

    with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
        results = list(ex.map(_tokenize_chunk, chunks))

    # 合并：拼接 input_ids，找 max_len，统一 pad
    all_input_ids: List[List[int]] = []
    for r in results:
        ids = r["input_ids"]
        if isinstance(ids[0], (list, tuple)):
            all_input_ids.extend(ids)
        else:
            all_input_ids.extend([[x] for x in ids])
    max_len = max(len(ids) for ids in all_input_ids)
    pad_id = getattr(tokenizer, "pad_token_id", None) or getattr(tokenizer, "eos_token_id", 0)

    # decoder-only 推荐左 padding，便于 batched generation
    pad_side = getattr(tokenizer, "padding_side", "left")
    padded = []
    attention_mask = []
    for ids in all_input_ids:
        pad_len = max_len - len(ids)
        if pad_side == "left":
            padded.append([pad_id] * pad_len + ids)
            attention_mask.append([0] * pad_len + [1] * len(ids))
        else:
            padded.append(ids + [pad_id] * pad_len)
            attention_mask.append([1] * len(ids) + [0] * pad_len)

    out: dict = {}
    if return_tensors == "pt":
        out["input_ids"] = torch.tensor(padded, dtype=torch.long)
        out["attention_mask"] = torch.tensor(attention_mask, dtype=torch.long)
    else:
        out["input_ids"] = padded
        out["attention_mask"] = attention_mask

    # BatchEncoding 兼容：可被当作 dict 使用
    return out


def get_default_tokenize_workers() -> int:
    """默认 tokenize 并行线程数。"""
    n = os.cpu_count() or 4
    return min(4, max(1, n))
