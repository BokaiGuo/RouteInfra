# SPDX-License-Identifier: Apache-2.0
"""Single-flight model loading, leases, and recoverable LRU eviction."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from threading import Condition, RLock
from typing import Any, Callable, Iterator, Optional

from routeinfra.contracts import ExecutionPlan


class InstanceState(str, Enum):
    LOADING = "loading"
    READY = "ready"
    DRAINING = "draining"
    FAILED = "failed"


@dataclass
class InstanceRecord:
    key: str
    state: InstanceState
    runtime: Any
    memory_bytes: int
    active_leases: int = 0
    pinned: bool = False
    last_used: float = 0.0
    error: str = ""


Loader = Callable[[ExecutionPlan], Any]
Unloader = Callable[[Any], None]


class ColdLoadManager:
    def __init__(self, *, capacity_bytes: int) -> None:
        if capacity_bytes <= 0:
            raise ValueError("capacity_bytes must be positive")
        self.capacity_bytes = capacity_bytes
        self._records: dict[str, InstanceRecord] = {}
        self._loading: set[str] = set()
        self._lock = RLock()
        self._condition = Condition(self._lock)

    @staticmethod
    def key(plan: ExecutionPlan) -> str:
        return f"{plan.model.identity}:{plan.profile.profile_id}"

    def get(self, plan: ExecutionPlan) -> Optional[InstanceRecord]:
        with self._lock:
            return self._records.get(self.key(plan))

    def _required_memory(self, plan: ExecutionPlan) -> int:
        return max(0, int(plan.profile.options.get("memory_bytes") or 0))

    def _reserve_capacity(self, required: int, unload: Optional[Unloader]) -> None:
        if required > self.capacity_bytes:
            raise MemoryError("model instance exceeds agent capacity")
        used = sum(item.memory_bytes for item in self._records.values() if item.state is InstanceState.READY)
        victims = sorted(
            (
                item
                for item in self._records.values()
                if item.state is InstanceState.READY and item.active_leases == 0 and not item.pinned
            ),
            key=lambda item: item.last_used,
        )
        while used + required > self.capacity_bytes and victims:
            victim = victims.pop(0)
            victim.state = InstanceState.DRAINING
            if unload is not None:
                unload(victim.runtime)
            used -= victim.memory_bytes
            self._records.pop(victim.key, None)
        if used + required > self.capacity_bytes:
            raise MemoryError("no evictable model instance can satisfy memory request")

    def ensure_loaded(
        self,
        plan: ExecutionPlan,
        load: Loader,
        *,
        unload: Optional[Unloader] = None,
        timeout_s: float = 300.0,
    ) -> InstanceRecord:
        key = self.key(plan)
        deadline = time.monotonic() + timeout_s
        with self._condition:
            while key in self._loading:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("timed out waiting for model cold load")
                self._condition.wait(timeout=remaining)
            existing = self._records.get(key)
            if existing is not None and existing.state is InstanceState.READY:
                existing.last_used = time.monotonic()
                return existing
            self._loading.add(key)
            self._reserve_capacity(self._required_memory(plan), unload)

        try:
            runtime = load(plan)
            record = InstanceRecord(
                key=key,
                state=InstanceState.READY,
                runtime=runtime,
                memory_bytes=self._required_memory(plan),
                last_used=time.monotonic(),
            )
        except Exception as exc:
            record = InstanceRecord(
                key=key,
                state=InstanceState.FAILED,
                runtime=None,
                memory_bytes=0,
                last_used=time.monotonic(),
                error=str(exc),
            )
            with self._condition:
                self._records[key] = record
                self._loading.discard(key)
                self._condition.notify_all()
            raise

        with self._condition:
            self._records[key] = record
            self._loading.discard(key)
            self._condition.notify_all()
            return record

    @contextmanager
    def lease(self, plan: ExecutionPlan) -> Iterator[InstanceRecord]:
        key = self.key(plan)
        with self._lock:
            record = self._records.get(key)
            if record is None or record.state is not InstanceState.READY:
                raise RuntimeError("model instance is not ready")
            record.active_leases += 1
            record.last_used = time.monotonic()
        try:
            yield record
        finally:
            with self._lock:
                record.active_leases = max(0, record.active_leases - 1)
                record.last_used = time.monotonic()
