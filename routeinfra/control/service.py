# SPDX-License-Identifier: Apache-2.0
"""In-process controller domain service; HTTP is a thin transport over this API."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from threading import RLock
from typing import Any, Optional
from uuid import uuid4

from routeinfra.contracts import RouteReceipt, RouteRequest, utc_now
from routeinfra.plugins import DeviceSnapshot
from routeinfra.routing.planner import EvidenceRouter, RoutingCandidate
from .security import PlanSigner


@dataclass(frozen=True)
class NodeRecord:
    node_id: str
    endpoint: str
    last_heartbeat: datetime
    free_memory_bytes: Optional[int] = None
    device_snapshot: Optional[DeviceSnapshot] = None
    plugin_candidates: tuple[dict[str, Any], ...] = ()

    def healthy_at(self, now: datetime, timeout: timedelta) -> bool:
        return now - self.last_heartbeat <= timeout


class ControllerService:
    def __init__(
        self,
        *,
        store: Any,
        signer: PlanSigner,
        router: Optional[EvidenceRouter] = None,
        heartbeat_timeout: timedelta = timedelta(seconds=30),
    ) -> None:
        self.store = store
        self.signer = signer
        self.router = router or EvidenceRouter()
        self.heartbeat_timeout = heartbeat_timeout
        self._nodes: dict[str, NodeRecord] = {}
        self._candidates: dict[tuple[str, str, str], RoutingCandidate] = {}
        self._lock = RLock()

    def heartbeat(
        self,
        node_id: str,
        endpoint: str,
        *,
        free_memory_bytes: Optional[int] = None,
        device_snapshot: Optional[DeviceSnapshot] = None,
        plugin_candidates: tuple[dict[str, Any], ...] = (),
        now: Optional[datetime] = None,
    ) -> NodeRecord:
        record = NodeRecord(
            node_id,
            endpoint,
            now or utc_now(),
            free_memory_bytes,
            device_snapshot,
            tuple(dict(item) for item in plugin_candidates),
        )
        with self._lock:
            self._nodes[node_id] = record
        return record

    def publish_candidate(self, candidate: RoutingCandidate) -> None:
        key = (candidate.node_id, candidate.model.variant_id, candidate.profile.profile_id)
        with self._lock:
            self._candidates[key] = candidate
            self._nodes.setdefault(
                candidate.node_id,
                NodeRecord(candidate.node_id, candidate.agent_endpoint, candidate.capability.issued_at),
            )
        self.store.register_model(candidate.model)
        self.store.put_capability(candidate.capability)
        for receipt in candidate.quality_receipts:
            self.store.put_quality(receipt)

    def candidates(self, now: Optional[datetime] = None) -> list[RoutingCandidate]:
        timestamp = now or utc_now()
        with self._lock:
            records = dict(self._nodes)
            candidates = list(self._candidates.values())
        result: list[RoutingCandidate] = []
        for candidate in candidates:
            node = records.get(candidate.node_id)
            if node is None or not node.healthy_at(timestamp, self.heartbeat_timeout):
                continue
            result.append(
                replace(
                    candidate,
                    agent_endpoint=node.endpoint,
                    free_memory_bytes=(
                        node.free_memory_bytes
                        if node.free_memory_bytes is not None
                        else candidate.free_memory_bytes
                    ),
                    device_snapshot=node.device_snapshot or candidate.device_snapshot,
                    plugin_candidates=(
                        node.plugin_candidates or candidate.plugin_candidates
                    ),
                )
            )
        return result

    def route(self, request: RouteRequest, *, now: Optional[datetime] = None) -> RouteReceipt:
        timestamp = now or utc_now()
        receipt = self.router.route(request, self.candidates(timestamp), now=timestamp)
        plan = receipt.selected_plan
        if plan is None:
            return receipt
        plan = replace(plan, lease_id=f"lease-{uuid4().hex}")
        signed = self.signer.sign(plan)
        signed_receipt = replace(receipt, selected_plan=signed)
        self.store.put_route_receipt(signed_receipt)
        return signed_receipt

    def list_active_nodes(self, now: Optional[datetime] = None) -> list[NodeRecord]:
        """Return list of healthy nodes based on recent heartbeats."""
        timestamp = now or utc_now()
        with self._lock:
            records = list(self._nodes.values())
        return [rec for rec in records if rec.healthy_at(timestamp, self.heartbeat_timeout)]

    def list_candidates(self, now: Optional[datetime] = None) -> list[RoutingCandidate]:
        """Return list of active routing candidates."""
        return self.candidates(now)
