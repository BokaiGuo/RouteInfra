# SPDX-License-Identifier: Apache-2.0
"""
异构流水线 - CPU tokenization 与 GPU 计算重叠。

流水线阶段：
  Stage 1 (CPU): Tokenization
  Stage 2 (CPU→GPU): Transfer (pin_memory + non_blocking)
  Stage 3 (GPU): Model forward

重叠策略：GPU 执行 batch N 的 Stage 3 时，CPU 并行执行 batch N+1 的 Stage 1+2。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, Future
from typing import Any, Callable, Iterator, List, Optional, Tuple

from .config import HeterogeneousConfig, get_default_heterogeneous_config


def create_heterogeneous_prefetch_iterator(
    prompts: List[str],
    batch_size: int,
    tokenize_fn: Callable[[List[str]], Any],
    move_fn: Callable[[Any], Any],
    config: Optional[HeterogeneousConfig] = None,
) -> Iterator[Tuple[List[str], Any]]:
    """
    异构预取迭代器：CPU 并行准备多批，与 GPU 计算重叠。

    Args:
        prompts: prompt 列表
        batch_size: 每批大小
        tokenize_fn: 批量 tokenize，返回 BatchEncoding/dict
        move_fn: 移至 device（通常含 pin_memory + non_blocking）
        config: 异构配置，None 使用默认

    Yields:
        (batch_prompts, prepared_enc) 元组，enc 已在 device 上
    """
    cfg = config or get_default_heterogeneous_config()
    prefetch_depth = max(1, min(cfg.prefetch_depth, 4))
    max_workers = max(1, cfg.tokenize_max_workers)

    if batch_size <= 1 or len(prompts) <= 1:
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            enc = tokenize_fn(batch)
            enc = move_fn(enc)
            yield batch, enc
        return

    def _prepare(batch: List[str]) -> Any:
        enc = tokenize_fn(batch)
        return move_fn(enc)

    batches = [
        prompts[i : i + batch_size]
        for i in range(0, len(prompts), batch_size)
        if i < len(prompts)
    ]
    if not batches:
        return

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        pending: dict[int, Future] = {}
        for i in range(len(batches)):
            if i not in pending:
                pending[i] = ex.submit(_prepare, batches[i])
            for j in range(1, prefetch_depth + 1):
                if i + j < len(batches) and (i + j) not in pending:
                    pending[i + j] = ex.submit(_prepare, batches[i + j])
            enc = pending.pop(i).result()
            yield batches[i], enc


def create_heterogeneous_prefetch_iterator_simple(
    prompts: List[str],
    batch_size: int,
    tokenize_fn: Callable[[List[str]], Any],
    move_fn: Callable[[Any], Any],
    prefetch_depth: int = 1,
    max_workers: int = 2,
) -> Iterator[Tuple[List[str], Any]]:
    """
    简化版异构预取（prefetch_depth=1 即单批 ahead，与原 create_batch_prefetch_iterator 等价）。
    """
    cfg = HeterogeneousConfig(prefetch_depth=prefetch_depth, tokenize_max_workers=max_workers)
    return create_heterogeneous_prefetch_iterator(prompts, batch_size, tokenize_fn, move_fn, cfg)
