# SPDX-License-Identifier: Apache-2.0
"""
批量预取（参考 SGLang Zero-Overhead Scheduling）。

GPU 执行当前 batch 时，CPU 异步准备下一 batch 的 tokenize 与传输。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, Future
from typing import Any, Callable, Iterator, List, Optional, Tuple


def create_batch_prefetch_iterator(
    prompts: List[str],
    batch_size: int,
    tokenize_fn: Callable[[List[str]], Any],
    move_fn: Callable[[Any], Any],
    max_workers: int = 1,
) -> Iterator[Tuple[List[str], Any]]:
    """
    生成 (batch_prompts, prepared_enc) 的迭代器，下一批在后台预取。

    Args:
        prompts: prompt 列表
        batch_size: 每批大小
        tokenize_fn: 批量 tokenize
        move_fn: 移至 device
        max_workers: 预取线程数
    """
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

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        next_future: Optional[Future] = None
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            if next_future is not None:
                enc = next_future.result()
            else:
                enc = _prepare(batch)
            if i + batch_size < len(prompts):
                next_batch = prompts[i + batch_size : i + 2 * batch_size]
                next_future = ex.submit(_prepare, next_batch)
            yield batch, enc
