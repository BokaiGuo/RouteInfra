# SPDX-License-Identifier: Apache-2.0
"""Deterministic mock remote KV runtime for CI-friendly hybrid tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import RLock
from typing import Any, Dict, List, Mapping, Optional, Sequence

from routeinfra.fusion_infer.kv_controller.base import (
    AsyncHandle,
    BlockSpec,
    MatchPlan,
    WaitPolicy,
    WaitResult,
)


@dataclass
class MockRemoteKVBehavior:
    """One deterministic remote-KV behavior for a matched prefix."""

    matched_len: int = 0
    ready: bool = True
    effective_len: Optional[int] = None
    timed_out: bool = False
    tier: str = "gpu"
    past_key_values: Any = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class MockRemoteKVService:
    """In-process remote KV service with configurable hit/miss/timeout behavior."""

    def __init__(
        self,
        name: str,
        *,
        num_layers: int = 2,
        num_kv_heads: int = 2,
        head_dim: int = 64,
        device: str = "cpu",
    ) -> None:
        self.name = name
        self.num_layers = max(1, int(num_layers))
        self.num_kv_heads = max(1, int(num_kv_heads))
        self.head_dim = max(1, int(head_dim))
        self.device = device
        self.default_behavior = MockRemoteKVBehavior()
        self._entries: Dict[tuple[str, tuple[int, ...]], MockRemoteKVBehavior] = {}
        self._handles: Dict[str, MockRemoteKVBehavior] = {}
        self._behavior_sequence: List[MockRemoteKVBehavior] = []
        self._sequence_index = 0
        self._lock = RLock()
        self._handle_counter = 0
        self.match_calls = 0
        self.prefetch_calls = 0
        self.wait_calls = 0
        self.get_past_key_values_calls = 0

    def configure_prefix(
        self,
        scope: str,
        token_ids: Sequence[int],
        *,
        matched_len: Optional[int] = None,
        ready: bool = True,
        effective_len: Optional[int] = None,
        timed_out: bool = False,
        tier: str = "gpu",
        past_key_values: Any = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        key = (str(scope), tuple(int(token_id) for token_id in token_ids))
        length = len(key[1]) if matched_len is None else max(0, int(matched_len))
        with self._lock:
            self._entries[key] = MockRemoteKVBehavior(
                matched_len=length,
                ready=bool(ready),
                effective_len=effective_len,
                timed_out=bool(timed_out),
                tier=tier,
                past_key_values=past_key_values,
                metadata=dict(metadata or {}),
            )

    def set_default_behavior(
        self,
        *,
        matched_len: int = 0,
        ready: bool = True,
        effective_len: Optional[int] = None,
        timed_out: bool = False,
        tier: str = "gpu",
    ) -> None:
        with self._lock:
            self.default_behavior = MockRemoteKVBehavior(
                matched_len=max(0, int(matched_len)),
                ready=bool(ready),
                effective_len=effective_len,
                timed_out=bool(timed_out),
                tier=tier,
            )

    def clear_entries(self) -> None:
        with self._lock:
            self._entries.clear()

    def set_behavior_sequence(self, behaviors: Sequence[MockRemoteKVBehavior]) -> None:
        with self._lock:
            self._behavior_sequence = list(behaviors)
            self._sequence_index = 0

    def clear_behavior_sequence(self) -> None:
        with self._lock:
            self._behavior_sequence = []
            self._sequence_index = 0

    def reset_stats(self) -> None:
        with self._lock:
            self.match_calls = 0
            self.prefetch_calls = 0
            self.wait_calls = 0
            self.get_past_key_values_calls = 0

    def snapshot_stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "match_calls": self.match_calls,
                "prefetch_calls": self.prefetch_calls,
                "wait_calls": self.wait_calls,
                "get_past_key_values_calls": self.get_past_key_values_calls,
            }

    def match(self, scope: str, token_ids: Sequence[int]) -> MatchPlan:
        with self._lock:
            self.match_calls += 1
            behavior = self._resolve_behavior(scope, token_ids)
        matched_len = max(0, min(len(token_ids), int(behavior.matched_len)))
        blocks = []
        if matched_len > 0:
            blocks = [
                BlockSpec(
                    block_id=f"{scope}:0:{matched_len}",
                    valid_len=matched_len,
                    start_token_idx=0,
                    end_token_idx=matched_len,
                )
            ]
        plan = MatchPlan(matched_len=matched_len, blocks=blocks, tier=behavior.tier)
        plan._mock_behavior = behavior  # type: ignore[attr-defined]
        plan._mock_scope = str(scope)  # type: ignore[attr-defined]
        plan._mock_token_ids = tuple(int(token_id) for token_id in token_ids[:matched_len])  # type: ignore[attr-defined]
        return plan

    def prefetch(self, plan: MatchPlan) -> AsyncHandle:
        with self._lock:
            self.prefetch_calls += 1
            self._handle_counter += 1
            hid = f"mock_prefetch_{self._handle_counter}"
            behavior = self._behavior_from_plan(plan)
            self._handles[hid] = behavior
        status = "done" if behavior.ready and not behavior.timed_out else "pending"
        return AsyncHandle(id=hid, deadline_ts=0.0, status=status)

    def wait(
        self,
        handle: AsyncHandle,
        policy: WaitPolicy,
        deadline_ts: float = 0.0,
    ) -> WaitResult:
        del policy, deadline_ts
        with self._lock:
            self.wait_calls += 1
            behavior = self._handles.get(handle.id, self.default_behavior)
        if behavior.timed_out:
            return WaitResult(ready=False, effective_len=0, timed_out=True)
        if not behavior.ready:
            return WaitResult(ready=False, effective_len=0, timed_out=False)
        effective_len = behavior.effective_len
        if effective_len is None:
            effective_len = behavior.matched_len
        return WaitResult(
            ready=True,
            effective_len=max(0, int(effective_len)),
            timed_out=False,
        )

    def get_past_key_values(self, plan: MatchPlan) -> Optional[Any]:
        with self._lock:
            self.get_past_key_values_calls += 1
        behavior = self._behavior_from_plan(plan)
        effective_len = int(
            getattr(plan, "_mock_effective_len", None)
            or getattr(plan, "_hybrid_effective_len", None)
            or behavior.effective_len
            or behavior.matched_len
            or 0
        )
        if effective_len <= 0:
            return None
        if behavior.past_key_values is not None:
            return behavior.past_key_values
        return self._synthesize_past_key_values(effective_len)

    def _resolve_behavior(
        self,
        scope: str,
        token_ids: Sequence[int],
    ) -> MockRemoteKVBehavior:
        token_tuple = tuple(int(token_id) for token_id in token_ids)
        if self._behavior_sequence:
            index = min(self._sequence_index, len(self._behavior_sequence) - 1)
            behavior = self._behavior_sequence[index]
            self._sequence_index += 1
            return behavior
        candidates = []
        for (entry_scope, prefix), behavior in self._entries.items():
            if entry_scope not in {str(scope), "*"}:
                continue
            if len(prefix) <= len(token_tuple) and token_tuple[: len(prefix)] == prefix:
                candidates.append((len(prefix), behavior))
        if candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            return candidates[0][1]
        return self.default_behavior

    def _behavior_from_plan(self, plan: MatchPlan) -> MockRemoteKVBehavior:
        behavior = getattr(plan, "_mock_behavior", None)
        if behavior is not None:
            return behavior
        return self.default_behavior

    def _synthesize_past_key_values(self, matched_len: int) -> Any:
        import torch

        pkv = []
        for _ in range(self.num_layers):
            k = torch.zeros(
                1,
                self.num_kv_heads,
                matched_len,
                self.head_dim,
                device=self.device,
            )
            v = torch.zeros(
                1,
                self.num_kv_heads,
                matched_len,
                self.head_dim,
                device=self.device,
            )
            pkv.append((k, v))
        return tuple(pkv)


_MOCK_REMOTE_REGISTRY: Dict[str, MockRemoteKVService] = {}
_REGISTRY_LOCK = RLock()


def register_mock_remote_kv_service(name: str, service: MockRemoteKVService) -> MockRemoteKVService:
    normalized = _normalize_service_name(name)
    with _REGISTRY_LOCK:
        _MOCK_REMOTE_REGISTRY[normalized] = service
    return service


def get_mock_remote_kv_service(name: str) -> Optional[MockRemoteKVService]:
    normalized = _normalize_service_name(name)
    with _REGISTRY_LOCK:
        return _MOCK_REMOTE_REGISTRY.get(normalized)


def get_or_create_mock_remote_kv_service(
    name: str,
    *,
    num_layers: int = 2,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    device: str = "cpu",
) -> MockRemoteKVService:
    normalized = _normalize_service_name(name)
    with _REGISTRY_LOCK:
        service = _MOCK_REMOTE_REGISTRY.get(normalized)
        if service is None:
            service = MockRemoteKVService(
                normalized,
                num_layers=num_layers,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                device=device,
            )
            _MOCK_REMOTE_REGISTRY[normalized] = service
        return service


def clear_mock_remote_kv_services() -> None:
    with _REGISTRY_LOCK:
        _MOCK_REMOTE_REGISTRY.clear()


def _normalize_service_name(name: str) -> str:
    normalized = str(name).strip().strip("/")
    return normalized or "default"


def query_flag(query: Mapping[str, Sequence[str]], key: str, default: bool = False) -> bool:
    values = query.get(key)
    if not values:
        return default
    value = str(values[0]).strip().lower()
    return value in {"1", "true", "yes", "on"}


def query_int(query: Mapping[str, Sequence[str]], key: str, default: int) -> int:
    values = query.get(key)
    if not values:
        return default
    try:
        return int(values[0])
    except (TypeError, ValueError):
        return default


def query_csv_list(query: Mapping[str, Sequence[str]], key: str) -> List[str]:
    values = query.get(key)
    if not values:
        return []
    parts = []
    for value in values:
        parts.extend(item.strip() for item in str(value).split(","))
    return [item for item in parts if item]


def query_int_list(query: Mapping[str, Sequence[str]], key: str) -> List[int]:
    items = query_csv_list(query, key)
    parsed: List[int] = []
    for item in items:
        try:
            parsed.append(int(item))
        except (TypeError, ValueError):
            continue
    return parsed
