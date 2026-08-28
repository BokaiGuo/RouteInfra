# SPDX-License-Identifier: Apache-2.0
"""
请求调度（参考 SGLang RadixAttention、vLLM、LightLLM）。

对请求排序，优化 batch 效率与 KV cache 命中。
"""

from __future__ import annotations

from typing import List, Sequence, TypeVar

T = TypeVar("T")


def _lcp_len(a: str, b: str) -> int:
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    return i


def _est_tokens(prompt: str, input_len: int) -> int:
    return input_len if input_len > 0 else max(1, len(prompt) // 4)


def _get_prompt(r: object) -> str:
    return getattr(r, "prompt", "") or ""


def _get_input_len(r: object) -> int:
    return getattr(r, "input_len", 0) or 0


def _get_output_len(r: object) -> int:
    return getattr(r, "output_len", 128) or 128


def schedule_requests(
    requests: Sequence[T],
    policy: str = "fifo",
) -> List[T]:
    """
    按策略对请求排序。

    Args:
        requests: 请求列表（需有 prompt、input_len、output_len 属性）
        policy: fifo | length_asc | length_desc | sjf | lpm | prefix_chain | length_asc_prefix_chain

    Returns:
        排序后的新列表
    """
    reqs = list(requests)
    if policy == "fifo" or len(reqs) <= 1:
        return reqs
    if policy == "sjf":
        return sorted(reqs, key=lambda r: _get_output_len(r))
    if policy == "lpm":
        return sorted(
            reqs,
            key=lambda r: (_get_prompt(r)[:64], -_get_output_len(r)),
        )
    if policy == "length_asc":
        return sorted(reqs, key=lambda r: _est_tokens(_get_prompt(r), _get_input_len(r)))
    if policy == "length_desc":
        return sorted(reqs, key=lambda r: -_est_tokens(_get_prompt(r), _get_input_len(r)))
    if policy == "prefix_chain":
        return _prefix_chain(reqs)
    if policy == "length_asc_prefix_chain":
        sorted_by_len = sorted(reqs, key=lambda r: _est_tokens(_get_prompt(r), _get_input_len(r)))
        return _prefix_chain(sorted_by_len)
    return reqs


def _prefix_chain(reqs: List[T]) -> List[T]:
    """SGLang RadixAttention 风格：贪心链式排列，相邻请求共享最长前缀。"""
    if len(reqs) <= 1:
        return list(reqs)
    used = [False] * len(reqs)
    out: List[T] = []
    current = reqs[0]
    out.append(current)
    used[0] = True
    curr_prompt = _get_prompt(current)
    while len(out) < len(reqs):
        best_idx = -1
        best_len = -1
        for i, r in enumerate(reqs):
            if used[i]:
                continue
            plen = _lcp_len(curr_prompt, _get_prompt(r))
            if plen > best_len:
                best_len = plen
                best_idx = i
        if best_idx < 0:
            break
        current = reqs[best_idx]
        out.append(current)
        used[best_idx] = True
        curr_prompt = _get_prompt(current)
    for i, r in enumerate(reqs):
        if not used[i]:
            out.append(r)
    return out
