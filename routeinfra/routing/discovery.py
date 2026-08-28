# SPDX-License-Identifier: Apache-2.0
"""Local, side-effect-free discovery for the RouteInfra control plane."""

from __future__ import annotations

import json
import os
from importlib import metadata, util
from pathlib import Path
from typing import Any, Dict, Iterable, Optional
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

from .types import DeviceInfo, EnvironmentSnapshot, ModelInfo, RuntimeInfo

DEFAULT_OLLAMA_ENDPOINT = "http://127.0.0.1:11434"


def _package_version(distribution: str) -> Optional[str]:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def _request_json(url: str, *, timeout_s: float = 0.35) -> Dict[str, Any]:
    # Local endpoints must not be diverted through a workstation-wide proxy.
    opener = build_opener(ProxyHandler({}))
    with opener.open(url, timeout=timeout_s) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return payload if isinstance(payload, dict) else {}


def _cuda_device() -> DeviceInfo:
    try:
        import torch
    except ImportError:
        return DeviceInfo(kind="cpu", name="CPU")

    if not torch.cuda.is_available():
        return DeviceInfo(kind="cpu", name="CPU")

    index = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(index)
    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info(index)
    except Exception:
        total_bytes = int(properties.total_memory)
        free_bytes = None
    capability = torch.cuda.get_device_capability(index)
    return DeviceInfo(
        kind="cuda",
        name=torch.cuda.get_device_name(index),
        index=index,
        total_memory_bytes=int(total_bytes),
        free_memory_bytes=int(free_bytes) if free_bytes is not None else None,
        compute_capability=f"{capability[0]}.{capability[1]}",
        supports_bfloat16=bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)()),
        # FlashAttention availability is validated at execution time. This flag
        # only captures the device prerequisite for a candidate.
        supports_flash_attention=capability[0] >= 8,
    )


def _ollama_runtime(endpoint: str) -> tuple[RuntimeInfo, tuple[str, ...], tuple[str, ...]]:
    try:
        version_payload = _request_json(f"{endpoint.rstrip('/')}/api/version")
        tags_payload = _request_json(f"{endpoint.rstrip('/')}/api/tags")
        ps_payload = _request_json(f"{endpoint.rstrip('/')}/api/ps")
    except (OSError, URLError, ValueError, json.JSONDecodeError) as exc:
        return (
            RuntimeInfo(
                name="ollama",
                available=False,
                endpoint=endpoint,
                reason=f"Ollama endpoint unavailable: {type(exc).__name__}",
            ),
            (),
            (),
        )

    available_models = tuple(
        str(item.get("name"))
        for item in tags_payload.get("models", [])
        if isinstance(item, dict) and item.get("name")
    )
    running_models = tuple(
        str(item.get("name") or item.get("model"))
        for item in ps_payload.get("models", [])
        if isinstance(item, dict) and (item.get("name") or item.get("model"))
    )
    return (
        RuntimeInfo(
            name="ollama",
            available=True,
            version=str(version_payload.get("version") or "") or None,
            endpoint=endpoint,
            healthy=True,
            verified=True,
            running_models=running_models,
        ),
        available_models,
        running_models,
    )


def _runtime_info(
    *,
    module_name: str,
    distribution: str,
    name: str,
    verified: bool = False,
) -> RuntimeInfo:
    available = util.find_spec(module_name) is not None
    if not available:
        return RuntimeInfo(name=name, available=False, reason=f"{distribution} is not installed")
    return RuntimeInfo(
        name=name,
        available=True,
        version=_package_version(distribution),
        verified=verified,
        reason="" if verified else "package import is not execution evidence",
    )


def _first_integer(config: Dict[str, Any], keys: Iterable[str]) -> Optional[int]:
    for key in keys:
        value = config.get(key)
        if isinstance(value, int) and value > 0:
            return value
    return None


def _model_from_local_path(model_ref: str, path: Path) -> ModelInfo:
    config_path = path / "config.json"
    config: Dict[str, Any] = {}
    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            config = {}
    architecture = None
    architectures = config.get("architectures")
    if isinstance(architectures, list) and architectures:
        architecture = str(architectures[0])
    elif config.get("model_type"):
        architecture = str(config["model_type"])
    weight_bytes = None
    index_path = path / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            metadata_payload = json.loads(index_path.read_text(encoding="utf-8"))
            weight_bytes = int(metadata_payload.get("metadata", {}).get("total_size") or 0) or None
        except (OSError, ValueError, json.JSONDecodeError):
            pass
    if weight_bytes is None:
        files = list(path.glob("*.safetensors")) + list(path.glob("*.bin"))
        if files:
            weight_bytes = sum(item.stat().st_size for item in files if item.is_file()) or None
    parameter_count = None
    if weight_bytes:
        # This is only a rough identity fact, never used as a fit gate. The
        # byte size itself is the gate because quantization is observable there.
        parameter_count = weight_bytes // 2
    return ModelInfo(
        model_ref=model_ref,
        source="huggingface",
        model_id=path.name or model_ref,
        local_path=str(path.resolve()),
        architecture=architecture,
        parameter_count=parameter_count,
        weight_bytes=weight_bytes,
        context_length=_first_integer(
            config, ("max_position_embeddings", "max_sequence_length", "model_max_length")
        ),
        dtype=str(config.get("torch_dtype") or "") or None,
        quantization=(
            str(config.get("quantization_config", {}).get("quant_method"))
            if isinstance(config.get("quantization_config"), dict)
            and config["quantization_config"].get("quant_method")
            else None
        ),
    )


def _model_info(
    model_ref: str,
    *,
    ollama_models: tuple[str, ...],
    running_models: tuple[str, ...],
) -> ModelInfo:
    normalized = model_ref.removeprefix("ollama://")
    if model_ref.startswith("ollama://") or normalized in set(ollama_models):
        return ModelInfo(
            model_ref=model_ref,
            source="ollama",
            model_id=normalized,
            running=normalized in set(running_models),
        )
    path = Path(model_ref).expanduser()
    if path.is_dir():
        return _model_from_local_path(model_ref, path)
    return ModelInfo(
        model_ref=model_ref,
        source="huggingface",
        model_id=model_ref,
    )


def discover_environment(
    model_ref: str,
    *,
    ollama_endpoint: Optional[str] = None,
) -> EnvironmentSnapshot:
    """Observe local runtime facts without loading a model or launching a server."""
    endpoint = ollama_endpoint or os.environ.get(
        "ROUTEINFRA_OLLAMA_ENDPOINT", DEFAULT_OLLAMA_ENDPOINT
    )
    ollama, ollama_models, running_models = _ollama_runtime(endpoint)
    runtimes = {
        "ollama": ollama,
        # FusionInfer is in-process code, with a real execution adapter and
        # existing test coverage. Model-specific readiness remains separately
        # gated by the local weight footprint below.
        "fusion_infer": RuntimeInfo(
            name="fusion_infer",
            available=True,
            verified=True,
        ),
        "vllm": _runtime_info(module_name="vllm", distribution="vllm", name="vllm"),
        "sglang": _runtime_info(module_name="sglang", distribution="sglang", name="sglang"),
        "tensorrt_llm": _runtime_info(
            module_name="tensorrt_llm",
            distribution="tensorrt-llm",
            name="tensorrt_llm",
        ),
    }
    return EnvironmentSnapshot(
        device=_cuda_device(),
        model=_model_info(
            model_ref,
            ollama_models=ollama_models,
            running_models=running_models,
        ),
        runtimes=runtimes,
    )
