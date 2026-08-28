# SPDX-License-Identifier: Apache-2.0
"""FastAPI serving CLI for the research serving runtime."""

from __future__ import annotations

import json
import sys

from routeinfra.core.config import ConfigError, resolve_inference_config
from routeinfra.core.observability import record_run_context, reset_observability
from routeinfra.core.presets import framework_choices
from routeinfra.core.runtime_factory import build_inference_runtime_config, create_engine


def _is_missing_serve_dependency(exc: ModuleNotFoundError) -> bool:
    missing = exc.name or ""
    optional_modules = ("fastapi", "pydantic", "pydantic_core", "starlette", "uvicorn")
    return any(missing == module or missing.startswith(f"{module}.") for module in optional_modules)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="RouteInfra streaming serving facade")
    def _json_object_arg(raw: str) -> dict[str, object]:
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise argparse.ArgumentTypeError("需为合法 JSON 对象") from exc
        if not isinstance(value, dict):
            raise argparse.ArgumentTypeError("需为 JSON 对象")
        return dict(value)

    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--model", "--model-path", dest="model_path", type=str, default=None)
    parser.add_argument("--tokenizer", "--tokenizer-path", dest="tokenizer_path", type=str, default=None)
    parser.add_argument(
        "--framework",
        type=str,
        default=None,
        choices=framework_choices(),
    )
    parser.add_argument("--preset", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--dtype", type=str, default=None)
    parser.add_argument("--trust-remote-code", dest="trust_remote_code", action="store_true", default=None)
    parser.add_argument("--no-trust-remote-code", dest="trust_remote_code", action="store_false")
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--cache-policy", type=str, default=None)
    parser.add_argument("--schedule-policy", type=str, default=None)
    parser.add_argument("--remote-kv-endpoint", type=str, default=None)
    parser.add_argument("--remote-kv-model-config-json", type=_json_object_arg, default=None)
    parser.add_argument("--max-queue-size", type=int, default=None)
    parser.add_argument("--request-timeout-s", type=float, default=None)
    parser.add_argument("--parallel-strategy", type=str, default=None)
    parser.add_argument("--tensor-parallel-size", type=int, default=None)
    parser.add_argument("--pipeline-parallel-size", type=int, default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=None)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--swap-space", type=int, default=None)
    parser.add_argument("--cpu-offload-gb", type=int, default=None)
    parser.add_argument("--use-compile", dest="use_compile", action="store_true", default=None)
    parser.add_argument("--no-use-compile", dest="use_compile", action="store_false")
    parser.add_argument("--use-amp", dest="use_amp", action="store_true", default=None)
    parser.add_argument("--no-use-amp", dest="use_amp", action="store_false")
    parser.add_argument("--enforce-eager", dest="enforce_eager", action="store_true", default=None)
    parser.add_argument("--no-enforce-eager", dest="enforce_eager", action="store_false")
    parser.add_argument("--compile-backend", type=str, default=None)
    parser.add_argument("--compile-mode", type=str, default=None)
    parser.add_argument("--attn-implementation", type=str, default=None)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--log-level", type=str, default="info")
    parser.add_argument("--api-key", action="append", default=None)
    parser.add_argument("--default-tenant", type=str, default="default")
    parser.add_argument("--tenant-header", type=str, default="x-tenant-id")
    parser.add_argument("--rate-limit-rpm", type=int, default=None)
    parser.add_argument("--service-name", type=str, default="routeinfra.serve")
    parser.add_argument("--no-request-logging", dest="enable_request_logging", action="store_false", default=True)
    parser.add_argument("--request-log-to-file", dest="log_to_file", action="store_true", default=False)
    parser.add_argument("--no-request-log-console", dest="log_to_console", action="store_false", default=True)
    args = parser.parse_args()

    cli_overrides = {
        "inference": {},
        "request": {},
        "benchmark": {},
        "parallel": {},
        "optimization": {},
        "runtime": {},
        "output": {},
        "extra": {},
    }
    if args.model_path is not None:
        cli_overrides["inference"]["model_path"] = args.model_path
    if args.tokenizer_path is not None:
        cli_overrides["inference"]["tokenizer_path"] = args.tokenizer_path
    if args.framework is not None:
        cli_overrides["inference"]["framework"] = args.framework
    if args.preset is not None:
        cli_overrides["inference"]["preset"] = args.preset
    if args.batch_size is not None:
        cli_overrides["inference"]["batch_size"] = args.batch_size
    if args.device is not None:
        cli_overrides["inference"]["device"] = args.device
    if args.dtype is not None:
        cli_overrides["inference"]["dtype"] = args.dtype
    if args.max_new_tokens is not None:
        cli_overrides["inference"]["max_new_tokens"] = args.max_new_tokens
    if args.temperature is not None:
        cli_overrides["inference"]["temperature"] = args.temperature
    if args.top_p is not None:
        cli_overrides["inference"]["top_p"] = args.top_p
    if args.trust_remote_code is not None:
        cli_overrides["inference"]["trust_remote_code"] = args.trust_remote_code
    if args.parallel_strategy is not None:
        cli_overrides["parallel"]["parallel_strategy"] = args.parallel_strategy
    if args.tensor_parallel_size is not None:
        cli_overrides["parallel"]["tensor_parallel_size"] = args.tensor_parallel_size
    if args.pipeline_parallel_size is not None:
        cli_overrides["parallel"]["pipeline_parallel_size"] = args.pipeline_parallel_size
    if args.gpu_memory_utilization is not None:
        cli_overrides["parallel"]["gpu_memory_utilization"] = args.gpu_memory_utilization
    if args.max_model_len is not None:
        cli_overrides["parallel"]["max_model_len"] = args.max_model_len
    if args.swap_space is not None:
        cli_overrides["parallel"]["swap_space"] = args.swap_space
    if args.cpu_offload_gb is not None:
        cli_overrides["parallel"]["cpu_offload_gb"] = args.cpu_offload_gb
    if args.enforce_eager is not None:
        cli_overrides["parallel"]["enforce_eager"] = args.enforce_eager
    if args.use_compile is not None:
        cli_overrides["optimization"]["use_compile"] = args.use_compile
    if args.use_amp is not None:
        cli_overrides["optimization"]["use_amp"] = args.use_amp
    if args.compile_backend is not None:
        cli_overrides["optimization"]["compile_backend"] = args.compile_backend
    if args.compile_mode is not None:
        cli_overrides["optimization"]["compile_mode"] = args.compile_mode
    if args.attn_implementation is not None:
        cli_overrides["optimization"]["attn_implementation"] = args.attn_implementation
    if args.remote_kv_endpoint is not None:
        cli_overrides["runtime"]["remote_kv_endpoint"] = args.remote_kv_endpoint
    if args.remote_kv_model_config_json is not None:
        cli_overrides["runtime"]["remote_kv_model_config"] = args.remote_kv_model_config_json
    if args.max_queue_size is not None:
        cli_overrides["runtime"]["max_queue_size"] = args.max_queue_size
    if args.request_timeout_s is not None:
        cli_overrides["runtime"]["request_timeout_s"] = args.request_timeout_s
    if args.cache_policy is not None:
        cli_overrides["extra"]["cache_policy"] = args.cache_policy
    if args.schedule_policy is not None:
        cli_overrides["extra"]["schedule_policy"] = args.schedule_policy

    try:
        resolved = resolve_inference_config(
            config_path=args.config,
            profile_name=args.profile,
            cli_overrides=cli_overrides,
        )
    except ConfigError as exc:
        parser.error(str(exc))

    config = build_inference_runtime_config(resolved)
    engine = create_engine(config)

    try:
        from routeinfra.serve import ServeGovernanceConfig, create_serving_app
    except ModuleNotFoundError as exc:
        if _is_missing_serve_dependency(exc):
            raise RuntimeError(
                "未安装 serving 依赖；请执行 `pip install -e .[serve]` "
                "或 `pip install fastapi uvicorn`"
            ) from exc
        raise

    reset_observability()
    record_run_context(
        tool="serve",
        config_profile=resolved.profile_name,
        config_path=str(resolved.config_path),
        framework=config.framework,
        preset=config.preset,
        host=args.host,
        port=args.port,
        auth_enabled=bool(args.api_key),
        rate_limit_rpm=args.rate_limit_rpm,
        default_tenant=args.default_tenant,
    )

    governance = ServeGovernanceConfig(
        api_keys=[item for item in (args.api_key or []) if item],
        default_tenant=args.default_tenant,
        tenant_header=args.tenant_header,
        rate_limit_rpm=args.rate_limit_rpm,
        enable_request_logging=args.enable_request_logging,
        service_name=args.service_name,
        log_to_file=args.log_to_file,
        log_to_console=args.log_to_console,
    )

    app = create_serving_app(
        engine,
        default_request_timeout_s=config.request_timeout_s,
        manage_engine_lifecycle=True,
        governance=governance,
    )

    try:
        import uvicorn
    except ImportError as exc:
        raise RuntimeError("未安装 uvicorn，请先执行 `pip install fastapi uvicorn`") from exc

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level=args.log_level,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
