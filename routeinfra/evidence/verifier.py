# SPDX-License-Identifier: Apache-2.0
"""Real load-and-generate verification for model-specific capability receipts."""

from __future__ import annotations

import time
from datetime import datetime, timedelta
from typing import Any, Callable, Mapping, Optional

from routeinfra.contracts import (
    CapabilityReceipt,
    CapabilityState,
    ExecutionProfile,
    FailureCode,
    ModelVariant,
)


def classify_execution_failure(error: Exception) -> FailureCode:
    explicit_code = getattr(error, "failure_code", None)
    if isinstance(explicit_code, FailureCode):
        return explicit_code
    text = f"{type(error).__name__}: {error}".lower()
    if any(marker in text for marker in ("undefined symbol", "abi", "incompatible", "failed to load")):
        return FailureCode.RUNTIME_ABI_MISMATCH
    if any(marker in text for marker in ("out of memory", "oom", "cannot allocate memory")):
        return FailureCode.INSUFFICIENT_MEMORY
    if any(marker in text for marker in ("no such file", "not found", "modulenotfounderror")):
        return FailureCode.RUNTIME_NOT_INSTALLED
    if any(
        marker in text
        for marker in (
            "notimplementederror",
            "nyi:",
            "unsupported backend",
            "unsupported head",
            "head dimension",
            "head size",
            "not supported by triton",
            "not supported by flex",
        )
    ):
        return FailureCode.OPERATOR_UNSUPPORTED
    return FailureCode.RUNTIME_UNHEALTHY


class CapabilityVerifier:
    def __init__(self, *, valid_for: timedelta = timedelta(hours=24)) -> None:
        self.valid_for = valid_for

    def verify(
        self,
        *,
        node_id: str,
        runtime_version: str,
        runtime_fingerprint: str,
        device_fingerprint: str,
        model: ModelVariant,
        profile: ExecutionProfile,
        load: Callable[[], Any],
        generate: Callable[[Any], Optional[Mapping[str, float]]],
        unload: Optional[Callable[[Any], None]] = None,
        issued_at: Optional[datetime] = None,
    ) -> CapabilityReceipt:
        runtime = None
        checks = {"load": False, "generate": False}
        metrics: dict[str, float] = {}
        error: Optional[Exception] = None
        try:
            started = time.perf_counter()
            runtime = load()
            metrics["load_ms"] = (time.perf_counter() - started) * 1000.0
            checks["load"] = True

            started = time.perf_counter()
            observed = generate(runtime) or {}
            metrics["generate_ms"] = (time.perf_counter() - started) * 1000.0
            metrics.update({str(key): float(value) for key, value in observed.items()})
            checks["generate"] = True
        except Exception as exc:
            error = exc
        finally:
            if runtime is not None and unload is not None:
                try:
                    unload(runtime)
                except Exception as exc:
                    if error is None:
                        error = exc

        if error is None:
            return CapabilityReceipt.create(
                node_id=node_id,
                state=CapabilityState.VERIFIED,
                runtime_version=runtime_version,
                runtime_fingerprint=runtime_fingerprint,
                device_fingerprint=device_fingerprint,
                model=model,
                profile=profile,
                checks=checks,
                issued_at=issued_at,
                valid_for=self.valid_for,
                metrics=metrics,
            )
        return CapabilityReceipt.create(
            node_id=node_id,
            state=CapabilityState.UNAVAILABLE,
            runtime_version=runtime_version,
            runtime_fingerprint=runtime_fingerprint,
            device_fingerprint=device_fingerprint,
            model=model,
            profile=profile,
            checks=checks,
            issued_at=issued_at,
            valid_for=self.valid_for,
            metrics=metrics,
            failure_code=classify_execution_failure(error),
            failure_detail=f"{type(error).__name__}: {error}",
        )
