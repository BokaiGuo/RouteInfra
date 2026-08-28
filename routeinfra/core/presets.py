# SPDX-License-Identifier: Apache-2.0
"""FusionInfer presets and legacy engine compatibility helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class FusionInferPreset:
    """Named configuration for the FusionInfer research framework."""

    name: str
    description: str
    extra: Dict[str, Any] = field(default_factory=dict)
    experimental: bool = False
    engine_aliases: Tuple[str, ...] = ()


FUSION_INFER_PRESETS: Dict[str, FusionInferPreset] = {
    "research": FusionInferPreset(
        name="research",
        description=(
            "Mainline KV cache / scheduler research path with continuous batching "
            "and local paged KV."
        ),
        extra={
            "serving_mode": "continuous",
            "cache_policy": "local_paged",
            "schedule_policy": "length_asc",
            "use_pin_memory_input": True,
            "use_in_memory_kv_cache": True,
            "prefetch_min_tokens": 32,
            "tokenize_max_workers": 2,
        },
    ),
    "remote_hybrid": FusionInferPreset(
        name="remote_hybrid",
        description=(
            "Remote-first + local fallback + put-back path for hybrid KV "
            "research."
        ),
        extra={
            "serving_mode": "prefetch",
            "cache_policy": "local_native",
            "schedule_policy": "length_asc",
            "use_pin_memory_input": True,
            "use_in_memory_kv_cache": True,
            "use_remote_kv_put_back": True,
            "prefetch_min_tokens": 32,
            "tokenize_max_workers": 2,
        },
    ),
    "local_inmemory": FusionInferPreset(
        name="local_inmemory",
        description="Local in-memory KV reuse path for short shared prefixes.",
        extra={
            "serving_mode": "prefetch",
            "cache_policy": "local_inmemory",
            "schedule_policy": "length_asc",
            "use_pin_memory_input": True,
            "prefetch_min_tokens": 32,
            "tokenize_max_workers": 2,
        },
        experimental=True,
    ),
    "mooncake": FusionInferPreset(
        name="mooncake",
        description="Experimental Mooncake-inspired local radix/prefix preset.",
        extra={
            "serving_mode": "prefetch",
            "cache_policy": "local_radix",
            "schedule_policy": "length_asc",
            "use_pin_memory_input": True,
            "use_in_memory_kv_cache": True,
            "use_remote_kv_put_back": True,
            "prefetch_min_tokens": 32,
            "tokenize_max_workers": 2,
        },
        experimental=True,
        engine_aliases=("mooncake",),
    ),
    "sglang": FusionInferPreset(
        name="sglang",
        description="Experimental SGLang-style radix + prefix-chain preset.",
        extra={
            "serving_mode": "prefetch",
            "cache_policy": "local_radix",
            "schedule_policy": "prefix_chain",
            "use_pin_memory_input": True,
            "use_in_memory_kv_cache": True,
            "prefetch_min_tokens": 32,
            "tokenize_max_workers": 2,
        },
        experimental=True,
        engine_aliases=("sglang",),
    ),
    "native_vllm": FusionInferPreset(
        name="native_vllm",
        description="Experimental vLLM-style paged KV preset on FusionInfer.",
        extra={
            "serving_mode": "continuous",
            "cache_policy": "local_paged",
            "schedule_policy": "length_asc",
            "use_pin_memory_input": True,
            "prefetch_min_tokens": 32,
            "tokenize_max_workers": 2,
            "use_flash_attention_native": True,
        },
        experimental=True,
        engine_aliases=("native_vllm",),
    ),
    "vllm_style": FusionInferPreset(
        name="vllm_style",
        description="Experimental vLLM-style static batch preset.",
        extra={
            "serving_mode": "prefetch",
            "cache_policy": "local_inmemory",
            "schedule_policy": "length_asc",
            "use_pin_memory_input": True,
            "prefetch_min_tokens": 32,
            "tokenize_max_workers": 2,
        },
        experimental=True,
        engine_aliases=("vllm_style", "vllm_flexkv"),
    ),
}


LEGACY_FRAMEWORK_TO_PRESET: Dict[str, str] = {
    alias: preset.name
    for preset in FUSION_INFER_PRESETS.values()
    for alias in preset.engine_aliases
}


def preset_choices(include_experimental: bool = True) -> List[str]:
    """Return user-facing preset choices."""
    names = []
    for preset in FUSION_INFER_PRESETS.values():
        if not include_experimental and preset.experimental:
            continue
        names.append(preset.name)
    return names


def framework_choices(include_experimental: bool = True) -> List[str]:
    """Return supported framework names, including RouteInfra auto-routing."""
    names = ["auto", "baseline", "fusion_infer", "ollama"]
    for preset in FUSION_INFER_PRESETS.values():
        if not include_experimental and preset.experimental:
            continue
        names.extend(preset.engine_aliases)
    deduped: List[str] = []
    for name in names:
        if name not in deduped:
            deduped.append(name)
    return deduped


def resolve_framework_selection(selection: str) -> Tuple[str, Optional[str]]:
    """Map legacy engine names to the fusion_infer framework + preset."""
    normalized = selection.strip().lower()
    if normalized in {"auto", "baseline", "fusion_infer", "ollama"}:
        return normalized, None
    preset_name = LEGACY_FRAMEWORK_TO_PRESET.get(normalized)
    if preset_name is not None:
        return "fusion_infer", preset_name
    raise ValueError(f"未知框架或 preset: {selection}")


def merge_preset_extra(
    preset_name: Optional[str],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Merge preset defaults with call-site overrides."""
    merged = dict(extra or {})
    if preset_name is None:
        return merged
    preset = FUSION_INFER_PRESETS.get(preset_name)
    if preset is None:
        raise ValueError(f"未知 preset: {preset_name}")
    for key, value in preset.extra.items():
        merged.setdefault(key, value)
    merged.setdefault("preset_name", preset.name)
    merged.setdefault("preset_description", preset.description)
    merged.setdefault("preset_experimental", preset.experimental)
    return merged
