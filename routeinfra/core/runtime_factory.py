# SPDX-License-Identifier: Apache-2.0
"""Shared runtime config and engine factory helpers."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, Optional, Sequence, Tuple

from routeinfra.core.data import InferenceRequest
from routeinfra.core.engines import get_engine_class
from routeinfra.core.engines.base import EngineRunConfig
from routeinfra.core.presets import merge_preset_extra, resolve_framework_selection


@dataclass
class InferenceRuntimeConfig:
    framework: str = "fusion_infer"
    preset: Optional[str] = "research"
    model_path: str = ""
    tokenizer_path: Optional[str] = None
    trust_remote_code: bool = False
    dtype: str = "float16"
    device: str = "auto"
    batch_size: int = 1
    max_new_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0
    parallel_strategy: str = "none"
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    gpu_memory_utilization: float = 0.8
    max_model_len: int = 4096
    swap_space: int = 2
    cpu_offload_gb: int = 0
    enforce_eager: bool = False
    use_compile: bool = False
    use_amp: bool = True
    compile_backend: str = "inductor"
    compile_mode: str = "default"
    attn_implementation: str = "sdpa"
    request_timeout_s: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)


def build_inference_runtime_config(resolved: Any) -> InferenceRuntimeConfig:
    """Build a normalized runtime config from the stable config contract."""
    framework, legacy_preset = resolve_framework_selection(resolved.inference["framework"])
    preset = legacy_preset or resolved.inference["preset"]
    extra = merge_preset_extra(preset, resolved.extra)
    if resolved.runtime["remote_kv_endpoint"]:
        extra["remote_kv_endpoint"] = resolved.runtime["remote_kv_endpoint"]
    if resolved.runtime["remote_kv_model_config"]:
        extra["remote_kv_model_config"] = dict(resolved.runtime["remote_kv_model_config"])
    if resolved.runtime["max_queue_size"] is not None:
        extra["hybrid_max_queue_size"] = resolved.runtime["max_queue_size"]

    return InferenceRuntimeConfig(
        framework=framework,
        preset=preset,
        model_path=resolved.inference["model_path"],
        tokenizer_path=resolved.inference["tokenizer_path"],
        trust_remote_code=resolved.inference["trust_remote_code"],
        dtype=resolved.inference["dtype"],
        device=resolved.inference["device"],
        batch_size=resolved.inference["batch_size"],
        max_new_tokens=resolved.inference["max_new_tokens"],
        temperature=resolved.inference["temperature"],
        top_p=resolved.inference["top_p"],
        parallel_strategy=resolved.parallel["parallel_strategy"],
        tensor_parallel_size=resolved.parallel["tensor_parallel_size"],
        pipeline_parallel_size=resolved.parallel["pipeline_parallel_size"],
        gpu_memory_utilization=resolved.parallel["gpu_memory_utilization"],
        max_model_len=resolved.parallel["max_model_len"],
        swap_space=resolved.parallel["swap_space"],
        cpu_offload_gb=resolved.parallel["cpu_offload_gb"],
        enforce_eager=resolved.parallel["enforce_eager"],
        use_compile=resolved.optimization["use_compile"],
        use_amp=resolved.optimization["use_amp"],
        compile_backend=resolved.optimization["compile_backend"],
        compile_mode=resolved.optimization["compile_mode"],
        attn_implementation=resolved.optimization["attn_implementation"],
        request_timeout_s=resolved.runtime["request_timeout_s"],
        extra=extra,
    )


def build_engine_run_config(config: InferenceRuntimeConfig) -> EngineRunConfig:
    return EngineRunConfig(
        engine=config.framework,
        model_path=config.model_path,
        tokenizer_path=config.tokenizer_path,
        trust_remote_code=config.trust_remote_code,
        dtype=config.dtype,
        batch_size=config.batch_size,
        max_new_tokens=config.max_new_tokens,
        temperature=config.temperature,
        top_p=config.top_p,
        device=config.device,
        parallel_strategy=config.parallel_strategy,
        tensor_parallel_size=config.tensor_parallel_size,
        pipeline_parallel_size=config.pipeline_parallel_size,
        gpu_memory_utilization=config.gpu_memory_utilization,
        max_model_len=config.max_model_len,
        swap_space=config.swap_space,
        cpu_offload_gb=config.cpu_offload_gb,
        enforce_eager=config.enforce_eager,
        use_compile=config.use_compile,
        use_amp=config.use_amp,
        compile_backend=config.compile_backend,
        compile_mode=config.compile_mode,
        attn_implementation=config.attn_implementation,
        extra=config.extra,
    )


def create_engine(config: InferenceRuntimeConfig) -> Any:
    if config.framework == "auto":
        raise ValueError(
            "RouteInfra auto selection requires requests; "
            "call route_inference_runtime_config before create_engine"
        )
    engine_cls = get_engine_class(config.framework)
    if engine_cls is None:
        raise ValueError(f"未找到引擎: {config.framework}")
    return engine_cls(build_engine_run_config(config))


def route_inference_runtime_config(
    config: InferenceRuntimeConfig,
    requests: Sequence[InferenceRequest],
    *,
    router: Any = None,
) -> Tuple[InferenceRuntimeConfig, Any]:
    """Resolve framework=auto into a verified RouteInfra execution plan.

    Explicit framework choices remain fully deterministic and bypass routing.
    This preserves compatibility for experiments while making auto-routing an
    opt-in control-plane feature.
    """
    if config.framework != "auto":
        return config, None

    from routeinfra.routing import RouteInfraRouter, WorkloadProfile

    normalized = list(requests)
    input_tokens = max((max(0, int(item.input_len)) for item in normalized), default=0)
    output_tokens = max((max(1, int(item.output_len)) for item in normalized), default=1)
    extra = dict(config.extra or {})
    explicit_prefix_ratio = extra.get("route_prefix_reuse_ratio")
    if explicit_prefix_ratio is None:
        prefix_ratio = _estimate_prefix_reuse_ratio(normalized)
    else:
        prefix_ratio = float(explicit_prefix_ratio)
    preferred = extra.get("route_preferred_engines") or ()
    if isinstance(preferred, str):
        preferred = tuple(item.strip() for item in preferred.split(",") if item.strip())
    decision = (router or RouteInfraRouter()).route(
        config.model_path,
        WorkloadProfile(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            batch_size=max(1, config.batch_size, len(normalized)),
            prefix_reuse_ratio=prefix_ratio,
            latency_sensitive=bool(extra.get("route_latency_sensitive", False)),
            allow_cold_start=bool(extra.get("route_allow_cold_start", False)),
            preferred_engines=tuple(preferred),
        ),
    )

    routed_extra = dict(extra)
    routed_extra.update(
        {
            key: value
            for key, value in decision.execution_overrides.items()
            if key
            not in {
                "dtype",
                "use_amp",
                "attn_implementation",
                "device",
            }
        }
    )
    routed_extra["routeinfra"] = {
        "engine": decision.engine,
        "inference_backend": decision.inference_backend,
        "operator": decision.operator,
        "score": decision.score,
        "reasons": list(decision.reasons),
        "receipt": decision.receipt,
    }
    updates: Dict[str, Any] = {
        "framework": decision.engine,
        "preset": decision.preset,
        "extra": routed_extra,
    }
    for key in ("dtype", "use_amp", "attn_implementation", "device"):
        if key in decision.execution_overrides:
            updates[key] = decision.execution_overrides[key]
    return replace(config, **updates), decision


def maybe_warmup_engine(engine: Any, requests: Sequence[InferenceRequest]) -> None:
    if not requests:
        return
    if getattr(engine, "engine_name", "") != "fusion_infer":
        return
    if not hasattr(engine, "warmup_kv_cache"):
        return
    shared = longest_common_prefix([req.prompt for req in requests]).strip()
    if len(shared) >= 20:
        engine.warmup_kv_cache([shared])


def longest_common_prefix(prompts: Sequence[str]) -> str:
    if not prompts:
        return ""
    prefix = prompts[0]
    for prompt in prompts[1:]:
        while prefix and not prompt.startswith(prefix):
            prefix = prefix[:-1]
    return prefix


def _estimate_prefix_reuse_ratio(requests: Sequence[InferenceRequest]) -> float:
    if len(requests) < 2:
        return 0.0
    prefix = longest_common_prefix([request.prompt for request in requests])
    if not prefix:
        return 0.0
    shortest = min((max(1, len(request.prompt)) for request in requests), default=1)
    return min(1.0, len(prefix) / shortest)
