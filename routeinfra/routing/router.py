# SPDX-License-Identifier: Apache-2.0
"""Evidence-aware routing across local inference engines and execution operators."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .discovery import discover_environment
from .types import (
    EnvironmentSnapshot,
    RouteDecision,
    RouteSelectionError,
    RuntimeInfo,
    WorkloadProfile,
)

GiB = 1024**3


@dataclass
class _Candidate:
    engine: str
    inference_backend: str
    operator: str
    preset: Optional[str]
    execution_overrides: Dict[str, Any]
    score: float = 0.0
    reasons: List[str] = field(default_factory=list)
    rejections: List[str] = field(default_factory=list)

    @property
    def feasible(self) -> bool:
        return not self.rejections

    def to_receipt_dict(self) -> Dict[str, Any]:
        return {
            "engine": self.engine,
            "inference_backend": self.inference_backend,
            "operator": self.operator,
            "preset": self.preset,
            "feasible": self.feasible,
            "score": round(self.score, 3) if self.feasible else None,
            "reasons": list(self.reasons),
            "rejections": list(self.rejections),
            "execution_overrides": dict(self.execution_overrides),
        }


def _runtime(snapshot: EnvironmentSnapshot, name: str) -> RuntimeInfo:
    return snapshot.runtimes.get(
        name, RuntimeInfo(name=name, available=False, reason=f"{name} was not discovered")
    )


def _device_backend(snapshot: EnvironmentSnapshot) -> str:
    return "torch.cuda" if snapshot.device.kind == "cuda" else "torch.cpu"


def _fusion_operator(workload: WorkloadProfile) -> Tuple[str, str, Dict[str, Any], List[str]]:
    if workload.prefix_reuse_ratio >= 0.3 and workload.input_tokens >= 2048:
        return (
            "radix_kv+prefix_chain",
            "sglang",
            {
                "serving_mode": "prefetch",
                "cache_policy": "local_radix",
                "schedule_policy": "prefix_chain",
            },
            ["high prefix reuse selects token-level radix cache and prefix-chain scheduling"],
        )
    if workload.batch_size >= 2:
        return (
            "paged_kv+continuous_batching",
            "research",
            {
                "serving_mode": "continuous",
                "cache_policy": "local_paged",
                "schedule_policy": "length_asc",
            },
            ["batched workload selects paged KV and continuous batching"],
        )
    return (
        "local_kv+single_request_decode",
        "local_inmemory",
        {
            "serving_mode": "prefetch",
            "cache_policy": "local_inmemory",
            "schedule_policy": "length_asc",
        },
        ["single-request workload avoids continuous-batching admission overhead"],
    )


def _add_runtime_gate(candidate: _Candidate, runtime: RuntimeInfo) -> None:
    if not runtime.available:
        candidate.rejections.append(runtime.reason or f"{runtime.name} is unavailable")
    elif not runtime.verified:
        candidate.rejections.append(
            runtime.reason
            or f"{runtime.name} is installed but lacks an execution-verified receipt"
        )


def _add_local_weight_fit_gate(candidate: _Candidate, snapshot: EnvironmentSnapshot) -> None:
    """Reject only measured local weight footprints that cannot leave runtime headroom."""
    weights = snapshot.model.weight_bytes
    free = snapshot.device.free_memory_bytes
    if weights is None or free is None or snapshot.device.kind != "cuda":
        return
    # We reserve ten percent of the device for KV cache, temporary activations,
    # and allocator fragmentation. This is a feasibility gate, not a speed model.
    required = int(weights * 1.10)
    if required > free:
        candidate.rejections.append(
            "measured model weights require "
            f"{required / GiB:.2f} GiB including headroom, but only "
            f"{free / GiB:.2f} GiB is free"
        )


class RouteInfraRouter:
    """Select a verified local execution plan and emit a replayable receipt.

    RouteLLM routes a prompt across model quality/cost tiers. RouteInfra instead
    routes the same model workload across execution plans after feasibility and
    runtime-evidence gates. It never treats an importable package as a runnable
    backend.
    """

    def __init__(self, environment: Optional[EnvironmentSnapshot] = None) -> None:
        self._environment = environment

    def inspect(self, model_ref: str) -> EnvironmentSnapshot:
        return self._environment or discover_environment(model_ref)

    def route(self, model_ref: str, workload: WorkloadProfile) -> RouteDecision:
        snapshot = self.inspect(model_ref)
        candidates = list(self._candidates(snapshot, workload))
        feasible = [candidate for candidate in candidates if candidate.feasible]
        receipt = {
            "routeinfra_schema_version": "1.0",
            "environment": snapshot.to_dict(),
            "workload": workload.to_dict(),
            "candidates": [candidate.to_receipt_dict() for candidate in candidates],
        }
        if not feasible:
            details = [
                rejection
                for candidate in candidates
                for rejection in candidate.rejections
            ]
            message = "RouteInfra found no feasible execution plan"
            if details:
                message += ": " + "; ".join(details)
            raise RouteSelectionError(message, receipt)

        selected = max(feasible, key=lambda item: item.score)
        receipt["selected"] = selected.to_receipt_dict()
        return RouteDecision(
            engine=selected.engine,
            inference_backend=selected.inference_backend,
            operator=selected.operator,
            preset=selected.preset,
            execution_overrides=dict(selected.execution_overrides),
            reasons=tuple(selected.reasons),
            score=selected.score,
            receipt=receipt,
        )

    def _candidates(
        self,
        snapshot: EnvironmentSnapshot,
        workload: WorkloadProfile,
    ) -> Iterable[_Candidate]:
        model = snapshot.model
        device = snapshot.device

        ollama = _Candidate(
            engine="ollama",
            inference_backend="llama.cpp",
            operator="ollama.generate",
            preset=None,
            execution_overrides={"ollama_endpoint": _runtime(snapshot, "ollama").endpoint},
            score=100.0,
            reasons=[],
        )
        if model.source != "ollama":
            ollama.rejections.append("model is not an Ollama model")
        runtime = _runtime(snapshot, "ollama")
        if not runtime.available or not runtime.healthy:
            ollama.rejections.append(runtime.reason or "Ollama endpoint is not healthy")
        elif model.running:
            ollama.reasons.append("currently running model avoids model-load latency")
            if workload.latency_sensitive:
                ollama.score += 20.0
        elif workload.allow_cold_start:
            ollama.reasons.append("cold start allowed by workload policy")
            ollama.score -= 35.0
        else:
            ollama.rejections.append(
                "Ollama model is installed but not currently running; "
                "set allow_cold_start to permit a cold route"
            )
        if workload.preferred_engines and "ollama" not in workload.preferred_engines:
            ollama.rejections.append("engine excluded by workload preference")
        yield ollama

        operator, preset, overrides, operator_reasons = _fusion_operator(workload)
        fusion = _Candidate(
            engine="fusion_infer",
            inference_backend=_device_backend(snapshot),
            operator=operator,
            preset=preset,
            execution_overrides=overrides,
            score=60.0,
            reasons=list(operator_reasons),
        )
        if model.source == "ollama":
            fusion.rejections.append("Ollama GGUF model cannot be loaded by FusionInfer")
        _add_runtime_gate(fusion, _runtime(snapshot, "fusion_infer"))
        _add_local_weight_fit_gate(fusion, snapshot)
        if device.kind == "cuda":
            fusion.score += 12.0
            if device.supports_bfloat16:
                fusion.execution_overrides["use_amp"] = True
                fusion.execution_overrides["dtype"] = "bfloat16"
                fusion.reasons.append("CUDA device supports bfloat16")
            if device.supports_flash_attention:
                fusion.execution_overrides["attn_implementation"] = "flash_attention_2"
                fusion.reasons.append("CUDA device meets FlashAttention hardware prerequisite")
        else:
            fusion.score -= 25.0
            fusion.execution_overrides["dtype"] = "float32"
            fusion.reasons.append("CPU route selected; accelerator operators are disabled")
        if workload.preferred_engines and "fusion_infer" not in workload.preferred_engines:
            fusion.rejections.append("engine excluded by workload preference")
        yield fusion

        for name, operator_name, preset_name in (
            ("vllm", "paged_attention+continuous_batching", "native_vllm"),
            ("sglang", "radix_attention+prefix_cache", "sglang"),
            ("tensorrt_llm", "tensorrt_decode", None),
        ):
            candidate = _Candidate(
                engine=name,
                inference_backend=name,
                operator=operator_name,
                preset=preset_name,
                execution_overrides={},
                score=70.0,
                reasons=["candidate is considered only after runtime execution verification"],
            )
            if model.source == "ollama":
                candidate.rejections.append("Ollama GGUF model is not a supported model source")
            if device.kind != "cuda":
                candidate.rejections.append("candidate requires CUDA")
            _add_runtime_gate(candidate, _runtime(snapshot, name))
            _add_local_weight_fit_gate(candidate, snapshot)
            if name == "sglang" and workload.prefix_reuse_ratio >= 0.3:
                candidate.score += 20.0
            if name == "vllm" and workload.batch_size >= 2:
                candidate.score += 15.0
            if workload.preferred_engines and name not in workload.preferred_engines:
                candidate.rejections.append("engine excluded by workload preference")
            yield candidate
