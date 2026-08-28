# SPDX-License-Identifier: Apache-2.0
"""Stable config contract for CLI entrypoints."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional

import yaml

from routeinfra.core.presets import preset_choices, resolve_framework_selection

DEFAULT_CONFIG_PATH = Path(__file__).with_name("default.yaml")
DEFAULT_SCHEMA_VERSION = "1.0"
CONFIG_SECTIONS = (
    "inference",
    "request",
    "benchmark",
    "parallel",
    "optimization",
    "runtime",
    "output",
    "extra",
)
ROOT_KEYS = {"schema_version", "defaults", "profiles"}
PROFILE_KEYS = set(CONFIG_SECTIONS) | {"description"}
SECTION_KEYS: Dict[str, Optional[set[str]]] = {
    "inference": {
        "framework",
        "preset",
        "model_path",
        "tokenizer_path",
        "trust_remote_code",
        "dtype",
        "device",
        "batch_size",
        "max_new_tokens",
        "temperature",
        "top_p",
    },
    "request": {"dataset_path", "input_len", "output_len", "num_samples"},
    "benchmark": {"batch_sizes", "cache_policies", "schedule_policies"},
    "parallel": {
        "parallel_strategy",
        "tensor_parallel_size",
        "pipeline_parallel_size",
        "gpu_memory_utilization",
        "max_model_len",
        "swap_space",
        "cpu_offload_gb",
        "enforce_eager",
    },
    "optimization": {
        "use_compile",
        "use_amp",
        "compile_backend",
        "compile_mode",
        "attn_implementation",
    },
    "runtime": {
        "remote_kv_endpoint",
        "remote_kv_model_config",
        "max_queue_size",
        "request_timeout_s",
    },
    "output": {"output_dir", "output_metrics", "observability_jsonl", "observability_append"},
    "extra": None,
}


class ConfigError(ValueError):
    """Base config error."""


class ConfigFileError(ConfigError):
    """Raised when a config file cannot be loaded."""


class ConfigValidationError(ConfigError):
    """Raised when config values are invalid."""


@dataclass(frozen=True)
class ResolvedConfig:
    """Resolved config values after defaults/profile/env/CLI merging."""

    schema_version: str
    profile_name: str
    config_path: Path
    values: Dict[str, Dict[str, Any]]
    sources: Dict[str, str]

    @property
    def inference(self) -> Dict[str, Any]:
        return dict(self.values["inference"])

    @property
    def request(self) -> Dict[str, Any]:
        return dict(self.values["request"])

    @property
    def benchmark(self) -> Dict[str, Any]:
        return dict(self.values["benchmark"])

    @property
    def parallel(self) -> Dict[str, Any]:
        return dict(self.values["parallel"])

    @property
    def optimization(self) -> Dict[str, Any]:
        return dict(self.values["optimization"])

    @property
    def runtime(self) -> Dict[str, Any]:
        return dict(self.values["runtime"])

    @property
    def output(self) -> Dict[str, Any]:
        return dict(self.values["output"])

    @property
    def extra(self) -> Dict[str, Any]:
        return dict(self.values["extra"])


def _coerce_bool(value: Any, path: str, *, allow_none: bool = True) -> Optional[bool]:
    if value is None:
        if allow_none:
            return None
        raise ConfigValidationError(f"{path} 不能为空")
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    raise ConfigValidationError(f"{path} 需为布尔值")


def _coerce_int(value: Any, path: str, *, allow_none: bool = True, minimum: Optional[int] = None) -> Optional[int]:
    if value is None:
        if allow_none:
            return None
        raise ConfigValidationError(f"{path} 不能为空")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigValidationError(f"{path} 需为整数") from exc
    if minimum is not None and parsed < minimum:
        raise ConfigValidationError(f"{path} 需 >= {minimum}")
    return parsed


def _coerce_float(
    value: Any,
    path: str,
    *,
    allow_none: bool = True,
    minimum: Optional[float] = None,
) -> Optional[float]:
    if value is None:
        if allow_none:
            return None
        raise ConfigValidationError(f"{path} 不能为空")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigValidationError(f"{path} 需为数字") from exc
    if minimum is not None and parsed < minimum:
        raise ConfigValidationError(f"{path} 需 >= {minimum}")
    return parsed


def _coerce_string(value: Any, path: str, *, allow_none: bool = True) -> Optional[str]:
    if value is None:
        if allow_none:
            return None
        raise ConfigValidationError(f"{path} 不能为空")
    if not isinstance(value, str):
        raise ConfigValidationError(f"{path} 需为字符串")
    normalized = value.strip()
    if not normalized and not allow_none:
        raise ConfigValidationError(f"{path} 不能为空字符串")
    return normalized or None


def _coerce_object(value: Any, path: str) -> Optional[Dict[str, Any]]:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ConfigValidationError(f"{path} 需为对象")
    return dict(value)


def _coerce_json_object(raw: str, path: str) -> Dict[str, Any]:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ConfigValidationError(f"{path} 需为合法 JSON 对象") from exc
    if not isinstance(value, dict):
        raise ConfigValidationError(f"{path} 需为 JSON 对象")
    return dict(value)


def _coerce_string_list(value: Any, path: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        items = [item.strip() for item in value.split(",") if item.strip()]
        if not items:
            raise ConfigValidationError(f"{path} 不能为空")
        return items
    if isinstance(value, list):
        items = []
        for idx, item in enumerate(value):
            items.append(_coerce_string(item, f"{path}[{idx}]", allow_none=False) or "")
        return items
    raise ConfigValidationError(f"{path} 需为字符串列表")


def _coerce_int_list(value: Any, path: str) -> list[int]:
    if value is None:
        return []
    if isinstance(value, str):
        items = [item.strip() for item in value.split(",") if item.strip()]
        if not items:
            raise ConfigValidationError(f"{path} 不能为空")
        return [_coerce_int(item, f"{path}[{idx}]", allow_none=False, minimum=1) or 0 for idx, item in enumerate(items)]
    if isinstance(value, list):
        return [_coerce_int(item, f"{path}[{idx}]", allow_none=False, minimum=1) or 0 for idx, item in enumerate(value)]
    raise ConfigValidationError(f"{path} 需为整数列表")


def _normalize_document_shape(data: Dict[str, Any]) -> Dict[str, Any]:
    if "defaults" in data or "profiles" in data:
        normalized = dict(data)
        normalized.setdefault("defaults", {})
        normalized.setdefault("profiles", {})
        normalized.setdefault("schema_version", DEFAULT_SCHEMA_VERSION)
        return normalized

    defaults: Dict[str, Any] = {}
    request_section: Dict[str, Any] = {}
    for section in CONFIG_SECTIONS:
        raw_section = data.get(section)
        if raw_section is not None:
            defaults[section] = raw_section

    legacy_inference = defaults.get("inference")
    if isinstance(legacy_inference, dict):
        legacy_inference = dict(legacy_inference)
        if "model" in legacy_inference and "model_path" not in legacy_inference:
            legacy_inference["model_path"] = legacy_inference.pop("model")
        if "tokenizer" in legacy_inference and "tokenizer_path" not in legacy_inference:
            legacy_inference["tokenizer_path"] = legacy_inference.pop("tokenizer")
        if "dataset" in legacy_inference:
            request_section["dataset_path"] = legacy_inference.pop("dataset")
        defaults["inference"] = legacy_inference

    legacy_parallel = defaults.get("parallel")
    if isinstance(legacy_parallel, dict):
        legacy_parallel = dict(legacy_parallel)
        if "strategy" in legacy_parallel and "parallel_strategy" not in legacy_parallel:
            legacy_parallel["parallel_strategy"] = legacy_parallel.pop("strategy")
        legacy_parallel.pop("data_parallel_size", None)
        defaults["parallel"] = legacy_parallel

    legacy_optimization = defaults.get("optimization")
    if isinstance(legacy_optimization, dict):
        legacy_optimization = dict(legacy_optimization)
        legacy_optimization.pop("enable_graph_optimization", None)
        defaults["optimization"] = legacy_optimization

    if request_section:
        merged_request = dict(defaults.get("request") or {})
        merged_request.update(request_section)
        defaults["request"] = merged_request
    return {
        "schema_version": str(data.get("schema_version") or DEFAULT_SCHEMA_VERSION),
        "defaults": defaults,
        "profiles": {},
    }


def _validate_document_shape(document: Dict[str, Any]) -> None:
    unknown_root = set(document) - ROOT_KEYS
    if unknown_root:
        raise ConfigValidationError(f"配置根节点存在未知字段: {', '.join(sorted(unknown_root))}")
    for section_name in ("defaults",):
        section = document.get(section_name)
        if not isinstance(section, dict):
            raise ConfigValidationError(f"{section_name} 需为对象")
        _validate_config_block(section, section_name)
    profiles = document.get("profiles", {})
    if not isinstance(profiles, dict):
        raise ConfigValidationError("profiles 需为对象")
    for profile_name, profile_body in profiles.items():
        if not isinstance(profile_body, dict):
            raise ConfigValidationError(f"profiles.{profile_name} 需为对象")
        unknown_profile = set(profile_body) - PROFILE_KEYS
        if unknown_profile:
            raise ConfigValidationError(
                f"profiles.{profile_name} 存在未知字段: {', '.join(sorted(unknown_profile))}"
            )
        _validate_config_block(profile_body, f"profiles.{profile_name}")


def _validate_config_block(block: Dict[str, Any], path: str) -> None:
    unknown_sections = set(block) - set(CONFIG_SECTIONS) - {"description"}
    if unknown_sections:
        raise ConfigValidationError(f"{path} 存在未知 section: {', '.join(sorted(unknown_sections))}")
    for section_name, section_value in block.items():
        if section_name == "description":
            continue
        if not isinstance(section_value, dict):
            raise ConfigValidationError(f"{path}.{section_name} 需为对象")
        allowed_keys = SECTION_KEYS[section_name]
        if allowed_keys is None:
            continue
        unknown_keys = set(section_value) - allowed_keys
        if unknown_keys:
            raise ConfigValidationError(
                f"{path}.{section_name} 存在未知字段: {', '.join(sorted(unknown_keys))}"
            )


def _merge_section(
    target: Dict[str, Dict[str, Any]],
    source: Dict[str, Any],
    source_name: str,
    sources: Dict[str, str],
) -> None:
    for section_name, section_value in source.items():
        if section_name == "description":
            continue
        if section_name not in CONFIG_SECTIONS or section_value is None:
            continue
        if not isinstance(section_value, dict):
            raise ConfigValidationError(f"{source_name}.{section_name} 需为对象")
        if section_name == "extra":
            target["extra"].update(section_value)
            for key in section_value:
                sources[f"extra.{key}"] = source_name
            continue
        target[section_name].update(section_value)
        for key in section_value:
            sources[f"{section_name}.{key}"] = source_name


def _build_env_overrides(env: Mapping[str, str]) -> Dict[str, Dict[str, Any]]:
    def _build(path: str, parser: Callable[[str], Any]) -> Any:
        raw = env.get(path)
        if raw is None or raw == "":
            return None
        return parser(raw)

    env_map: Dict[str, tuple[str, str, Callable[[str], Any]]] = {
        "ROUTEINFRA_FRAMEWORK": ("inference", "framework", str),
        "ROUTEINFRA_PRESET": ("inference", "preset", str),
        "ROUTEINFRA_MODEL_PATH": ("inference", "model_path", str),
        "ROUTEINFRA_TOKENIZER_PATH": ("inference", "tokenizer_path", str),
        "ROUTEINFRA_TRUST_REMOTE_CODE": ("inference", "trust_remote_code", lambda v: _coerce_bool(v, "env.ROUTEINFRA_TRUST_REMOTE_CODE", allow_none=False)),
        "ROUTEINFRA_DTYPE": ("inference", "dtype", str),
        "ROUTEINFRA_DEVICE": ("inference", "device", str),
        "ROUTEINFRA_BATCH_SIZE": ("inference", "batch_size", lambda v: _coerce_int(v, "env.ROUTEINFRA_BATCH_SIZE", allow_none=False, minimum=1)),
        "ROUTEINFRA_MAX_NEW_TOKENS": ("inference", "max_new_tokens", lambda v: _coerce_int(v, "env.ROUTEINFRA_MAX_NEW_TOKENS", allow_none=False, minimum=1)),
        "ROUTEINFRA_TEMPERATURE": ("inference", "temperature", lambda v: _coerce_float(v, "env.ROUTEINFRA_TEMPERATURE", allow_none=False, minimum=0.0)),
        "ROUTEINFRA_TOP_P": ("inference", "top_p", lambda v: _coerce_float(v, "env.ROUTEINFRA_TOP_P", allow_none=False, minimum=0.0)),
        "ROUTEINFRA_DATASET_PATH": ("request", "dataset_path", str),
        "ROUTEINFRA_INPUT_LEN": ("request", "input_len", lambda v: _coerce_int(v, "env.ROUTEINFRA_INPUT_LEN", allow_none=False, minimum=1)),
        "ROUTEINFRA_OUTPUT_LEN": ("request", "output_len", lambda v: _coerce_int(v, "env.ROUTEINFRA_OUTPUT_LEN", allow_none=False, minimum=1)),
        "ROUTEINFRA_NUM_SAMPLES": ("request", "num_samples", lambda v: _coerce_int(v, "env.ROUTEINFRA_NUM_SAMPLES", allow_none=False, minimum=1)),
        "ROUTEINFRA_CONCURRENCY": ("benchmark", "batch_sizes", lambda v: _coerce_int_list(v, "env.ROUTEINFRA_CONCURRENCY")),
        "ROUTEINFRA_CACHE_POLICIES": ("benchmark", "cache_policies", lambda v: _coerce_string_list(v, "env.ROUTEINFRA_CACHE_POLICIES")),
        "ROUTEINFRA_SCHEDULE_POLICIES": ("benchmark", "schedule_policies", lambda v: _coerce_string_list(v, "env.ROUTEINFRA_SCHEDULE_POLICIES")),
        "ROUTEINFRA_PARALLEL_STRATEGY": ("parallel", "parallel_strategy", str),
        "ROUTEINFRA_TENSOR_PARALLEL_SIZE": ("parallel", "tensor_parallel_size", lambda v: _coerce_int(v, "env.ROUTEINFRA_TENSOR_PARALLEL_SIZE", allow_none=False, minimum=1)),
        "ROUTEINFRA_PIPELINE_PARALLEL_SIZE": ("parallel", "pipeline_parallel_size", lambda v: _coerce_int(v, "env.ROUTEINFRA_PIPELINE_PARALLEL_SIZE", allow_none=False, minimum=1)),
        "ROUTEINFRA_GPU_MEMORY_UTILIZATION": ("parallel", "gpu_memory_utilization", lambda v: _coerce_float(v, "env.ROUTEINFRA_GPU_MEMORY_UTILIZATION", allow_none=False, minimum=0.0)),
        "ROUTEINFRA_MAX_MODEL_LEN": ("parallel", "max_model_len", lambda v: _coerce_int(v, "env.ROUTEINFRA_MAX_MODEL_LEN", allow_none=False, minimum=1)),
        "ROUTEINFRA_SWAP_SPACE": ("parallel", "swap_space", lambda v: _coerce_int(v, "env.ROUTEINFRA_SWAP_SPACE", allow_none=False, minimum=0)),
        "ROUTEINFRA_CPU_OFFLOAD_GB": ("parallel", "cpu_offload_gb", lambda v: _coerce_int(v, "env.ROUTEINFRA_CPU_OFFLOAD_GB", allow_none=False, minimum=0)),
        "ROUTEINFRA_ENFORCE_EAGER": ("parallel", "enforce_eager", lambda v: _coerce_bool(v, "env.ROUTEINFRA_ENFORCE_EAGER", allow_none=False)),
        "ROUTEINFRA_USE_COMPILE": ("optimization", "use_compile", lambda v: _coerce_bool(v, "env.ROUTEINFRA_USE_COMPILE", allow_none=False)),
        "ROUTEINFRA_USE_AMP": ("optimization", "use_amp", lambda v: _coerce_bool(v, "env.ROUTEINFRA_USE_AMP", allow_none=False)),
        "ROUTEINFRA_COMPILE_BACKEND": ("optimization", "compile_backend", str),
        "ROUTEINFRA_COMPILE_MODE": ("optimization", "compile_mode", str),
        "ROUTEINFRA_ATTN_IMPLEMENTATION": ("optimization", "attn_implementation", str),
        "ROUTEINFRA_REMOTE_KV_ENDPOINT": ("runtime", "remote_kv_endpoint", str),
        "ROUTEINFRA_REMOTE_KV_MODEL_CONFIG_JSON": (
            "runtime",
            "remote_kv_model_config",
            lambda v: _coerce_json_object(v, "env.ROUTEINFRA_REMOTE_KV_MODEL_CONFIG_JSON"),
        ),
        "ROUTEINFRA_MAX_QUEUE_SIZE": ("runtime", "max_queue_size", lambda v: _coerce_int(v, "env.ROUTEINFRA_MAX_QUEUE_SIZE", allow_none=False, minimum=1)),
        "ROUTEINFRA_REQUEST_TIMEOUT_S": ("runtime", "request_timeout_s", lambda v: _coerce_float(v, "env.ROUTEINFRA_REQUEST_TIMEOUT_S", allow_none=False, minimum=0.0)),
        "ROUTEINFRA_OUTPUT_DIR": ("output", "output_dir", str),
        "ROUTEINFRA_OUTPUT_METRICS": ("output", "output_metrics", str),
        "ROUTEINFRA_OBSERVABILITY_JSONL": ("output", "observability_jsonl", str),
        "ROUTEINFRA_OBSERVABILITY_APPEND": (
            "output",
            "observability_append",
            lambda v: _coerce_bool(v, "env.ROUTEINFRA_OBSERVABILITY_APPEND", allow_none=False),
        ),
    }

    overrides: Dict[str, Dict[str, Any]] = {section: {} for section in CONFIG_SECTIONS}
    for env_name, (section_name, key, parser) in env_map.items():
        value = _build(env_name, parser)
        if value is not None:
            overrides[section_name][key] = value
    return overrides


def _coerce_sections(values: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    inference = dict(values["inference"])
    request = dict(values["request"])
    benchmark = dict(values["benchmark"])
    parallel = dict(values["parallel"])
    optimization = dict(values["optimization"])
    runtime = dict(values["runtime"])
    output = dict(values["output"])
    extra = dict(values["extra"])

    inference["framework"] = _coerce_string(inference.get("framework"), "inference.framework") or "fusion_infer"
    inference["preset"] = _coerce_string(inference.get("preset"), "inference.preset")
    inference["model_path"] = _coerce_string(inference.get("model_path"), "inference.model_path")
    inference["tokenizer_path"] = _coerce_string(inference.get("tokenizer_path"), "inference.tokenizer_path")
    inference["trust_remote_code"] = _coerce_bool(
        inference.get("trust_remote_code"),
        "inference.trust_remote_code",
        allow_none=False,
    )
    inference["dtype"] = _coerce_string(inference.get("dtype"), "inference.dtype", allow_none=False)
    inference["device"] = _coerce_string(inference.get("device"), "inference.device", allow_none=False)
    inference["batch_size"] = _coerce_int(inference.get("batch_size"), "inference.batch_size", allow_none=False, minimum=1)
    inference["max_new_tokens"] = _coerce_int(
        inference.get("max_new_tokens"),
        "inference.max_new_tokens",
        allow_none=False,
        minimum=1,
    )
    inference["temperature"] = _coerce_float(
        inference.get("temperature"),
        "inference.temperature",
        allow_none=False,
        minimum=0.0,
    )
    inference["top_p"] = _coerce_float(inference.get("top_p"), "inference.top_p", allow_none=False, minimum=0.0)

    request["dataset_path"] = _coerce_string(request.get("dataset_path"), "request.dataset_path")
    request["input_len"] = _coerce_int(request.get("input_len"), "request.input_len", minimum=1)
    request["output_len"] = _coerce_int(request.get("output_len"), "request.output_len", minimum=1)
    request["num_samples"] = _coerce_int(request.get("num_samples"), "request.num_samples", allow_none=False, minimum=1)

    benchmark["batch_sizes"] = _coerce_int_list(benchmark.get("batch_sizes"), "benchmark.batch_sizes")
    benchmark["cache_policies"] = _coerce_string_list(benchmark.get("cache_policies"), "benchmark.cache_policies")
    benchmark["schedule_policies"] = _coerce_string_list(benchmark.get("schedule_policies"), "benchmark.schedule_policies")

    parallel["parallel_strategy"] = _coerce_string(parallel.get("parallel_strategy"), "parallel.parallel_strategy", allow_none=False)
    parallel["tensor_parallel_size"] = _coerce_int(
        parallel.get("tensor_parallel_size"),
        "parallel.tensor_parallel_size",
        allow_none=False,
        minimum=1,
    )
    parallel["pipeline_parallel_size"] = _coerce_int(
        parallel.get("pipeline_parallel_size"),
        "parallel.pipeline_parallel_size",
        allow_none=False,
        minimum=1,
    )
    parallel["gpu_memory_utilization"] = _coerce_float(
        parallel.get("gpu_memory_utilization"),
        "parallel.gpu_memory_utilization",
        allow_none=False,
        minimum=0.0,
    )
    parallel["max_model_len"] = _coerce_int(parallel.get("max_model_len"), "parallel.max_model_len", allow_none=False, minimum=1)
    parallel["swap_space"] = _coerce_int(parallel.get("swap_space"), "parallel.swap_space", allow_none=False, minimum=0)
    parallel["cpu_offload_gb"] = _coerce_int(parallel.get("cpu_offload_gb"), "parallel.cpu_offload_gb", allow_none=False, minimum=0)
    parallel["enforce_eager"] = _coerce_bool(parallel.get("enforce_eager"), "parallel.enforce_eager", allow_none=False)

    optimization["use_compile"] = _coerce_bool(optimization.get("use_compile"), "optimization.use_compile", allow_none=False)
    optimization["use_amp"] = _coerce_bool(optimization.get("use_amp"), "optimization.use_amp", allow_none=False)
    optimization["compile_backend"] = _coerce_string(
        optimization.get("compile_backend"),
        "optimization.compile_backend",
        allow_none=False,
    )
    optimization["compile_mode"] = _coerce_string(
        optimization.get("compile_mode"),
        "optimization.compile_mode",
        allow_none=False,
    )
    optimization["attn_implementation"] = _coerce_string(
        optimization.get("attn_implementation"),
        "optimization.attn_implementation",
        allow_none=False,
    )

    runtime["remote_kv_endpoint"] = _coerce_string(runtime.get("remote_kv_endpoint"), "runtime.remote_kv_endpoint")
    runtime["remote_kv_model_config"] = _coerce_object(
        runtime.get("remote_kv_model_config"),
        "runtime.remote_kv_model_config",
    )
    runtime["max_queue_size"] = _coerce_int(runtime.get("max_queue_size"), "runtime.max_queue_size", minimum=1)
    runtime["request_timeout_s"] = _coerce_float(runtime.get("request_timeout_s"), "runtime.request_timeout_s", minimum=0.0)

    output["output_dir"] = _coerce_string(output.get("output_dir"), "output.output_dir")
    output["output_metrics"] = _coerce_string(output.get("output_metrics"), "output.output_metrics")
    output["observability_jsonl"] = _coerce_string(
        output.get("observability_jsonl"),
        "output.observability_jsonl",
    )
    output["observability_append"] = _coerce_bool(
        output.get("observability_append"),
        "output.observability_append",
        allow_none=False,
    )

    if not isinstance(extra, dict):
        raise ConfigValidationError("extra 需为对象")
    return {
        "inference": inference,
        "request": request,
        "benchmark": benchmark,
        "parallel": parallel,
        "optimization": optimization,
        "runtime": runtime,
        "output": output,
        "extra": extra,
    }


def _validate_framework_and_preset(
    inference: Dict[str, Any],
    sources: Dict[str, str],
) -> None:
    framework = inference["framework"]
    preset = inference.get("preset")
    normalized_framework, legacy_preset = resolve_framework_selection(framework)
    if legacy_preset is not None:
        preset_source = sources.get("inference.preset")
        if preset and preset != legacy_preset and preset_source in {"env", "cli"}:
            raise ConfigValidationError(
                "framework 使用 legacy alias 时不应再提供冲突的 preset；"
                f"当前 framework={framework}, preset={preset}"
            )
        inference["framework"] = normalized_framework
        inference["preset"] = legacy_preset
    if inference.get("preset") is None:
        raise ConfigValidationError("inference.preset 不能为空")
    if inference["preset"] not in set(preset_choices()):
        raise ConfigValidationError(
            f"未知 preset: {inference['preset']}；可用值: {', '.join(preset_choices())}"
        )


def _validate_request_contract(request: Dict[str, Any]) -> None:
    dataset_path = request.get("dataset_path")
    input_len = request.get("input_len")
    output_len = request.get("output_len")
    if dataset_path:
        return
    if input_len is None or output_len is None:
        raise ConfigValidationError(
            "需提供 request.dataset_path，或同时提供 request.input_len 与 request.output_len"
        )


def _validate_remote_kv_contract(values: Dict[str, Dict[str, Any]]) -> None:
    runtime = values["runtime"]
    endpoint = runtime.get("remote_kv_endpoint")
    if not endpoint:
        return
    if str(endpoint).startswith("mock://"):
        return

    model_config = runtime.get("remote_kv_model_config")
    if not model_config:
        raise ConfigValidationError(
            "runtime.remote_kv_model_config 不能为空；真实远程 KV 路径必须提供模型布局参数"
        )

    required_keys = ("num_layers", "num_kv_heads", "head_size")
    missing_keys = [key for key in required_keys if model_config.get(key) in (None, "")]
    if missing_keys:
        raise ConfigValidationError(
            "runtime.remote_kv_model_config 缺少字段: " + ", ".join(missing_keys)
        )


def _validate_tool_requirements(tool: str, values: Dict[str, Dict[str, Any]]) -> None:
    if not values["inference"].get("model_path"):
        raise ConfigValidationError(
            "缺少 inference.model_path；请通过 config、环境变量 ROUTEINFRA_MODEL_PATH 或 CLI 参数提供模型路径"
        )
    _validate_request_contract(values["request"])
    _validate_remote_kv_contract(values)
    if tool == "benchmark":
        if not values["benchmark"]["batch_sizes"]:
            raise ConfigValidationError("benchmark.batch_sizes 不能为空")
        if not values["benchmark"]["cache_policies"]:
            raise ConfigValidationError("benchmark.cache_policies 不能为空")
        if not values["benchmark"]["schedule_policies"]:
            raise ConfigValidationError("benchmark.schedule_policies 不能为空")


def _read_config_document(path: Path) -> Dict[str, Any]:
    """Read and normalize a single config document without fallback merging."""
    try:
        content = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigFileError(f"无法读取配置文件: {path}") from exc
    try:
        loaded = yaml.safe_load(content) or {}
    except yaml.YAMLError as exc:
        raise ConfigFileError(f"配置文件 YAML 解析失败: {path}") from exc
    if not isinstance(loaded, dict):
        raise ConfigValidationError(f"配置文件根节点需为对象: {path}")
    normalized = _normalize_document_shape(loaded)
    _validate_document_shape(normalized)
    return normalized


def _merge_config_documents(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = {
        "schema_version": str(override.get("schema_version") or base.get("schema_version") or DEFAULT_SCHEMA_VERSION),
        "defaults": {},
        "profiles": {},
    }

    for section in CONFIG_SECTIONS:
        merged_defaults = dict(base.get("defaults", {}).get(section) or {})
        merged_defaults.update(override.get("defaults", {}).get(section) or {})
        merged["defaults"][section] = merged_defaults

    merged_profiles: Dict[str, Dict[str, Any]] = {}
    for profile_name, profile_body in (base.get("profiles", {}) or {}).items():
        merged_profiles[profile_name] = {
            key: (dict(value) if isinstance(value, dict) else value)
            for key, value in profile_body.items()
        }
    for profile_name, profile_body in (override.get("profiles", {}) or {}).items():
        existing = merged_profiles.setdefault(profile_name, {})
        if "description" in profile_body:
            existing["description"] = profile_body["description"]
        for section in CONFIG_SECTIONS:
            if section not in profile_body:
                continue
            merged_section = dict(existing.get(section) or {})
            merged_section.update(profile_body.get(section) or {})
            existing[section] = merged_section
    merged["profiles"] = merged_profiles
    return merged


def load_config_document(config_path: Optional[str] = None) -> tuple[Path, Dict[str, Any]]:
    """Load and normalize a config document."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    base_document = _read_config_document(DEFAULT_CONFIG_PATH)
    if path.resolve() == DEFAULT_CONFIG_PATH.resolve():
        return path, base_document
    override_document = _read_config_document(path)
    merged_document = _merge_config_documents(base_document, override_document)
    _validate_document_shape(merged_document)
    return path, merged_document


def resolve_config(
    *,
    tool: str,
    config_path: Optional[str] = None,
    profile_name: Optional[str] = None,
    cli_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    env: Optional[Mapping[str, str]] = None,
) -> ResolvedConfig:
    """Resolve defaults + profile + env + CLI into a stable config object."""
    if tool not in {"benchmark", "infer"}:
        raise ConfigValidationError(f"未知工具类型: {tool}")
    path, document = load_config_document(config_path)
    env_map = env or os.environ
    selected_profile = (profile_name or env_map.get("ROUTEINFRA_PROFILE") or "research").strip()
    profiles = document.get("profiles", {})
    if not profiles:
        profiles = {"research": {}}
    if selected_profile not in profiles:
        available = ", ".join(sorted(profiles)) or "<none>"
        raise ConfigValidationError(f"未知 profile: {selected_profile}；可用 profile: {available}")

    merged: Dict[str, Dict[str, Any]] = {section: {} for section in CONFIG_SECTIONS}
    sources: Dict[str, str] = {}
    _merge_section(merged, document.get("defaults", {}), "defaults", sources)
    _merge_section(merged, profiles[selected_profile], f"profile:{selected_profile}", sources)
    _merge_section(merged, _build_env_overrides(env_map), "env", sources)
    if cli_overrides:
        _validate_config_block(cli_overrides, "cli")
        _merge_section(merged, cli_overrides, "cli", sources)
    coerced = _coerce_sections(merged)
    _validate_framework_and_preset(coerced["inference"], sources)
    _validate_tool_requirements(tool, coerced)
    return ResolvedConfig(
        schema_version=str(document.get("schema_version") or DEFAULT_SCHEMA_VERSION),
        profile_name=selected_profile,
        config_path=path,
        values=coerced,
        sources=sources,
    )


def resolve_benchmark_config(
    *,
    config_path: Optional[str] = None,
    profile_name: Optional[str] = None,
    cli_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    env: Optional[Mapping[str, str]] = None,
) -> ResolvedConfig:
    """Resolve benchmark CLI config."""
    return resolve_config(
        tool="benchmark",
        config_path=config_path,
        profile_name=profile_name,
        cli_overrides=cli_overrides,
        env=env,
    )


def resolve_inference_config(
    *,
    config_path: Optional[str] = None,
    profile_name: Optional[str] = None,
    cli_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    env: Optional[Mapping[str, str]] = None,
) -> ResolvedConfig:
    """Resolve inference CLI config."""
    return resolve_config(
        tool="infer",
        config_path=config_path,
        profile_name=profile_name,
        cli_overrides=cli_overrides,
        env=env,
    )


__all__ = [
    "ConfigError",
    "ConfigFileError",
    "ConfigValidationError",
    "ResolvedConfig",
    "DEFAULT_CONFIG_PATH",
    "load_config_document",
    "resolve_config",
    "resolve_benchmark_config",
    "resolve_inference_config",
]
