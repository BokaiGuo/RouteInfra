# SPDX-License-Identifier: Apache-2.0
"""Short-lived execution-plan signing and verification."""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import replace
from datetime import datetime
from typing import Optional

from routeinfra.contracts import ExecutionPlan, utc_now


class PlanVerificationError(ValueError):
    pass


class PlanSigner:
    def __init__(self, secret: bytes) -> None:
        if len(secret) < 32:
            raise ValueError("plan signing secret must contain at least 32 bytes")
        self._secret = bytes(secret)

    def _signature(self, plan: ExecutionPlan) -> str:
        payload = json.dumps(
            plan.unsigned_payload(), sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("utf-8")
        return hmac.new(self._secret, payload, hashlib.sha256).hexdigest()

    def sign(self, plan: ExecutionPlan) -> ExecutionPlan:
        unsigned = replace(plan, signature="")
        return replace(unsigned, signature=self._signature(unsigned))

    def verify(
        self,
        plan: ExecutionPlan,
        *,
        expected_node_id: str,
        now: Optional[datetime] = None,
    ) -> None:
        if plan.node_id != expected_node_id:
            raise PlanVerificationError("execution plan node does not match this agent")
        if plan.is_expired(now or utc_now()):
            raise PlanVerificationError("execution plan expired")
        expected = self._signature(replace(plan, signature=""))
        if not plan.signature or not hmac.compare_digest(plan.signature, expected):
            raise PlanVerificationError("execution plan signature is invalid")
