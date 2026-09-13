# SPDX-License-Identifier: Apache-2.0
"""
Continuous Batching 调度器 - 原生实现。

借鉴 vLLM/SGLang 的调度思路：
- 将请求分为 prefill 和 decode 两个阶段
- prefill: 新请求的 prompt 编码
- decode: 已 prefill 请求的逐个 token 生成
- 每轮可混合 prefill batch 与 decode batch
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, List, Optional


class RequestState(str, Enum):
    """请求状态。"""
    PENDING = "pending"      # 等待调度
    PREFILL = "prefill"     # 正在 prefill
    DECODE = "decode"       # 正在 decode
    FINISHED = "finished"   # 已完成


@dataclass
class ScheduledRequest:
    """调度中的请求。"""
    request_id: str
    token_ids: List[int]
    state: RequestState = RequestState.PENDING
    num_computed: int = 0
    max_new_tokens: int = 128


@dataclass
class SchedulerOutput:
    """调度器输出。"""
    # Prefill batch: 新请求
    prefill_requests: List[ScheduledRequest] = field(default_factory=list)
    # Decode batch: 正在进行 decode 的请求
    decode_requests: List[ScheduledRequest] = field(default_factory=list)
    # 已完成的 request_ids
    finished_ids: List[str] = field(default_factory=list)


class ContinuousBatchScheduler:
    """
    Continuous Batching 调度器。

    维护请求队列，每轮返回 prefill batch 与 decode batch。
    支持动态调整 batch size（通过 update_limits 方法）。
    """

    def __init__(
        self,
        max_prefill_tokens: int = 8192,
        max_decode_batch_size: int = 256,
    ) -> None:
        self.max_prefill_tokens = max_prefill_tokens
        self.max_decode_batch_size = max_decode_batch_size
        self._pending: List[ScheduledRequest] = []
        self._prefill_inflight: List[ScheduledRequest] = []
        self._decoding: List[ScheduledRequest] = []

    def update_limits(
        self,
        max_prefill_tokens: Optional[int] = None,
        max_decode_batch_size: Optional[int] = None,
    ) -> None:
        """更新调度限制（用于动态批处理）。"""
        if max_prefill_tokens is not None:
            self.max_prefill_tokens = max_prefill_tokens
        if max_decode_batch_size is not None:
            self.max_decode_batch_size = max_decode_batch_size

    def add_request(
        self,
        request_id: str,
        token_ids: List[int],
        max_new_tokens: int = 128,
    ) -> ScheduledRequest:
        """添加新请求。"""
        req = ScheduledRequest(
            request_id=request_id,
            token_ids=token_ids,
            state=RequestState.PENDING,
            max_new_tokens=max_new_tokens,
        )
        self._pending.append(req)
        return req

    def schedule(self) -> SchedulerOutput:
        """
        执行一轮调度。

        策略：优先填满 prefill（按 token 数限制），其余做 decode。
        """
        output = SchedulerOutput()
        prefill_tokens = 0

        # 1. 从 pending 选 prefill
        while self._pending and prefill_tokens < self.max_prefill_tokens:
            req = self._pending.pop(0)
            tokens_needed = len(req.token_ids) - req.num_computed
            if tokens_needed <= 0:
                req.state = RequestState.DECODE
                self._decoding.append(req)
                continue
            if prefill_tokens + tokens_needed > self.max_prefill_tokens and output.prefill_requests:
                self._pending.insert(0, req)
                break
            req.state = RequestState.PREFILL
            output.prefill_requests.append(req)
            self._prefill_inflight.append(req)
            prefill_tokens += tokens_needed

        # 2. 从 decoding 选 decode batch
        decode_count = 0
        new_decoding = []
        for req in self._decoding:
            if req.num_computed >= len(req.token_ids) + req.max_new_tokens:
                req.state = RequestState.FINISHED
                output.finished_ids.append(req.request_id)
                continue
            if decode_count < self.max_decode_batch_size:
                output.decode_requests.append(req)
                decode_count += 1
            new_decoding.append(req)
        self._decoding = new_decoding

        return output

    def update_after_prefill(self, request_id: str, num_computed: int) -> None:
        """Prefill 完成后更新请求，将请求移入 decode 队列。"""
        for i, req in enumerate(self._prefill_inflight):
            if req.request_id == request_id:
                req.num_computed = num_computed
                req.state = RequestState.DECODE
                self._decoding.append(req)
                self._prefill_inflight.pop(i)
                break

    def update_after_decode(self, request_id: str, num_computed_delta: int = 1) -> None:
        """Decode 一步后更新。"""
        for req in self._decoding:
            if req.request_id == request_id:
                req.num_computed += num_computed_delta
                break
