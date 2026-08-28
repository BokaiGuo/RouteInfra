# SPDX-License-Identifier: Apache-2.0
"""
请求调度（参考 LightLLM SJF、SGLang LPM、vLLM 长度分组）。

对请求排序，优化 batch 效率与 cache 命中。
"""

from __future__ import annotations

from typing import List, Sequence

from routeinfra.core.data import InferenceRequest


def _longest_common_prefix_len(a: str, b: str) -> int:
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    return i


def _estimate_prompt_tokens(req: InferenceRequest) -> int:
    """估算 prompt token 数（无 tokenizer 时用字符/4）。"""
    return req.input_len if req.input_len and req.input_len > 0 else max(1, len(req.prompt) // 4)


def schedule_requests(
    requests: Sequence[InferenceRequest],
    policy: str = "fifo",
) -> List[InferenceRequest]:
    """按策略对请求排序。

    Args:
        requests: 原始请求列表
        policy: fifo | sjf | lpm | length_asc | length_desc | prefix_chain | length_asc_prefix_chain
          - fifo: 保持原序
          - sjf: 短作业优先（按 output_len 升序），利于减少尾延迟
          - lpm: 最长前缀优先，相邻请求共享 prefix 利于 KV cache 命中
          - length_asc: 按 prompt 长度升序（vLLM 风格），相似长度 batch 减少 padding
          - length_desc: 按 prompt 长度降序
          - prefix_chain: SGLang RadixAttention 风格，贪心链式排列使相邻请求共享最长前缀

    Returns:
        排序后的请求列表（新列表，不修改原列表）
    """
    reqs = list(requests)
    if policy == "fifo" or len(reqs) <= 1:
        return reqs
    if policy == "sjf":
        return sorted(reqs, key=lambda r: r.output_len or 128)
    if policy == "lpm":
        return sorted(
            reqs,
            key=lambda r: (r.prompt[:64] if r.prompt else "", -(r.output_len or 128)),
        )
    if policy == "length_asc":
        return sorted(reqs, key=_estimate_prompt_tokens)
    if policy == "length_desc":
        return sorted(reqs, key=lambda r: -_estimate_prompt_tokens(r))
    if policy == "prefix_chain":
        return _prefix_chain(reqs)
    if policy == "length_asc_prefix_chain":
        return _length_asc_then_prefix_chain(reqs)
    return reqs


def _prefix_chain(reqs: List[InferenceRequest]) -> List[InferenceRequest]:
    """SGLang RadixAttention 风格：贪心链式排列，使相邻请求共享最长前缀以最大化 KV 复用。"""
    if len(reqs) <= 1:
        return list(reqs)
    used = [False] * len(reqs)
    out: List[InferenceRequest] = []
    current = reqs[0]
    out.append(current)
    used[0] = True
    while len(out) < len(reqs):
        best_idx = -1
        best_len = -1
        curr_prompt = current.prompt or ""
        for i, r in enumerate(reqs):
            if used[i]:
                continue
            plen = _longest_common_prefix_len(curr_prompt, r.prompt or "")
            if plen > best_len:
                best_len = plen
                best_idx = i
        if best_idx < 0:
            break
        current = reqs[best_idx]
        out.append(current)
        used[best_idx] = True
    for i, r in enumerate(reqs):
        if not used[i]:
            out.append(r)
    return out


def _length_asc_then_prefix_chain(reqs: List[InferenceRequest]) -> List[InferenceRequest]:
    """SGLang+vLLM 互补：先 length_asc 减少 padding，组内 prefix_chain 最大化 prefix 复用。"""
    if len(reqs) <= 1:
        return list(reqs)
    sorted_by_len = sorted(reqs, key=_estimate_prompt_tokens)
    return _prefix_chain(sorted_by_len)
