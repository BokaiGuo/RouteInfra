# SPDX-License-Identifier: Apache-2.0
"""
KV 控制面基础抽象。

统一 match / prefetch / wait 接口，支持多种 Prefetch 策略。
借鉴 SGLang HiCache 的 timeout 公式：
  timeout = prefetch_timeout_base + prefetch_timeout_per_ki_token * tokens / 1024
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, List, Protocol, runtime_checkable


class WaitPolicy(str, Enum):
    """Prefetch 等待策略（与 SGLang HiCache 一致）。"""
    BEST_EFFORT = "best_effort"
    TIMEOUT = "timeout"
    WAIT_COMPLETE = "wait_complete"


class PrefetchPolicy(str, Enum):
    """Prefetch 终止策略。"""
    BEST_EFFORT = "best_effort"
    TIMEOUT = "timeout"
    WAIT_COMPLETE = "wait_complete"


# 推荐默认参数（落地文档）
PREFETCH_TIMEOUT_BASE_MS = 5.0
PREFETCH_TIMEOUT_PER_KI_TOKEN_MS = 2.0
# 默认 32 便于短 prefix 测试；生产可设为 256
PREFETCH_MIN_TOKENS = 32
MAX_INFLIGHT_PREFETCH_REQ = 8
MAX_INFLIGHT_FETCH_BLOCKS = 32


def compute_prefetch_timeout_seconds(
    tokens_to_fetch: int,
    base_ms: float = PREFETCH_TIMEOUT_BASE_MS,
    per_ki_ms: float = PREFETCH_TIMEOUT_PER_KI_TOKEN_MS,
) -> float:
    """计算 prefetch 超时（秒）。"""
    import time
    timeout_ms = base_ms + per_ki_ms * (tokens_to_fetch / 1024)
    return (timeout_ms / 1000.0) if timeout_ms > 0 else 0.1


@dataclass
class BlockSpec:
    """单个 KV block 规格。"""
    block_id: str
    valid_len: int
    start_token_idx: int
    end_token_idx: int


@dataclass
class MatchPlan:
    """KV store match 结果。"""
    matched_len: int
    blocks: List[BlockSpec]
    tier: str = "gpu"
    est_bytes: int = 0
    est_cost_ms: float = 0.0


@dataclass
class AsyncHandle:
    """异步 prefetch 句柄。"""
    id: str
    deadline_ts: float
    status: str = "pending"


@dataclass
class WaitResult:
    """wait(handle, policy) 结果。"""
    ready: bool
    effective_len: int = 0
    timed_out: bool = False


@runtime_checkable
class KVStoreAdapter(Protocol):
    """KV 存储适配器协议。"""

    def match(self, scope: str, token_ids: List[int]) -> MatchPlan:
        """匹配 prefix，返回 MatchPlan。"""
        ...

    def prefetch(self, plan: MatchPlan) -> AsyncHandle:
        """启动异步 prefetch。"""
        ...

    def wait(
        self,
        handle: AsyncHandle,
        policy: WaitPolicy,
        deadline_ts: float = 0.0,
    ) -> WaitResult:
        """等待 prefetch 完成。"""
        ...

    def get(self, plan: MatchPlan, dst: Any) -> None:
        """（可选）将 blocks 拷贝到 dst。"""
        ...
