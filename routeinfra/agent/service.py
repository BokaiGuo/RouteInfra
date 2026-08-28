# SPDX-License-Identifier: Apache-2.0
"""Node Agent execution boundary."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Optional

from routeinfra.contracts import ExecutionPlan
from routeinfra.control.security import PlanSigner

from .lifecycle import ColdLoadManager, Loader, Unloader


class AgentService:
    def __init__(self, *, node_id: str, signer: PlanSigner, lifecycle: ColdLoadManager) -> None:
        self.node_id = node_id
        self.signer = signer
        self.lifecycle = lifecycle

    def execute(
        self,
        plan: ExecutionPlan,
        payload: dict[str, Any],
        *,
        load: Loader,
        invoke: Callable[[Any, dict[str, Any]], Any],
        unload: Optional[Unloader] = None,
        now: Optional[datetime] = None,
    ) -> Any:
        self.signer.verify(plan, expected_node_id=self.node_id, now=now)
        self.lifecycle.ensure_loaded(plan, load, unload=unload)
        with self.lifecycle.lease(plan) as instance:
            return invoke(instance.runtime, payload)
