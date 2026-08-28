# SPDX-License-Identifier: Apache-2.0
"""
批量预取（参考 SGLang Zero-Overhead Scheduling）。

在 GPU 执行当前 batch 时，CPU 异步准备下一 batch 的 tokenize + 传输，
实现 CPU/GPU 重叠，减少空转。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, Future
from typing import Any, Callable, Iterator, List, Optional

from routeinfra.core.data import InferenceRequest


def create_prefetch_iterator(
    requests: List[InferenceRequest],
    batch_size: int,
    tokenize_fn: Callable[[List[str]], Any],
    move_fn: Callable[[Any], Any],
    max_workers: int = 1,
) -> Iterator[tuple[List[InferenceRequest], Any]]:
    """
    生成 (batch_requests, prepared_inputs) 的迭代器，下一批在后台预取。

    Args:
        requests: 请求列表
        batch_size: 每批大小
        tokenize_fn: prompts -> BatchEncoding/dict
        move_fn: inputs -> device 上的 inputs
        max_workers: 预取线程数（通常 1 即可）
    """
    if batch_size <= 1 or len(requests) <= 1:
        for i in range(0, len(requests), batch_size):
            batch = requests[i:i + batch_size]
            prompts = [r.prompt for r in batch]
            inp = tokenize_fn(prompts)
            inp = move_fn(inp)
            yield batch, inp
        return

    def _prepare(batch: List[InferenceRequest]) -> Any:
        prompts = [r.prompt for r in batch]
        inp = tokenize_fn(prompts)
        return move_fn(inp)

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        next_future: Optional[Future] = None
        for i in range(0, len(requests), batch_size):
            batch = requests[i:i + batch_size]
            if next_future is not None:
                inp = next_future.result()
            else:
                inp = _prepare(batch)
            if i + batch_size < len(requests):
                next_batch = requests[i + batch_size:i + 2 * batch_size]
                next_future = ex.submit(_prepare, next_batch)
            yield batch, inp
