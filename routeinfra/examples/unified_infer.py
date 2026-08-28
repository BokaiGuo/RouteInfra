# SPDX-License-Identifier: Apache-2.0
"""Unified inference CLI for the FusionInfer research framework."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

from routeinfra.core.config import ConfigError, resolve_inference_config
from routeinfra.core.data import InferenceRequest, prepare_requests
from routeinfra.core.observability import (
    close_observability_exporter,
    configure_jsonl_exporter,
    export_observability_snapshot,
    record_request_metrics as record_request_observability,
    record_run_context,
    reset_observability,
    snapshot_observability,
)
from routeinfra.core.presets import framework_choices
from routeinfra.core.runtime_factory import (
    InferenceRuntimeConfig,
    build_inference_runtime_config,
    create_engine,
    maybe_warmup_engine,
    route_inference_runtime_config,
)
from routeinfra.core.runtime_metrics import summarize_request_metrics


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="RouteInfra unified inference")
    def _json_object_arg(raw: str) -> dict[str, Any]:
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise argparse.ArgumentTypeError("需为合法 JSON 对象") from exc
        if not isinstance(value, dict):
            raise argparse.ArgumentTypeError("需为 JSON 对象")
        return value

    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--input-len", type=int, default=None)
    parser.add_argument("--output-len", type=int, default=None)
    parser.add_argument("--num-samples", type=int, default=None)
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
    parser.add_argument("--output-metrics", type=str, default=None)
    parser.add_argument("--observability-jsonl", type=str, default=None)
    parser.add_argument("--observability-append", dest="observability_append", action="store_true", default=None)
    parser.add_argument("--no-observability-append", dest="observability_append", action="store_false")
    parser.add_argument("--route-allow-cold-start", dest="route_allow_cold_start", action="store_true", default=None)
    parser.add_argument("--no-route-allow-cold-start", dest="route_allow_cold_start", action="store_false")
    parser.add_argument("--route-latency-sensitive", dest="route_latency_sensitive", action="store_true", default=None)
    parser.add_argument("--no-route-latency-sensitive", dest="route_latency_sensitive", action="store_false")
    parser.add_argument("--route-preferred-engines", type=str, default=None)
    parser.add_argument("--route-prefix-reuse-ratio", type=float, default=None)
    parser.add_argument("--route-receipt", type=str, default=None)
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
    if args.dataset is not None:
        cli_overrides["request"]["dataset_path"] = args.dataset
    if args.input_len is not None:
        cli_overrides["request"]["input_len"] = args.input_len
    if args.output_len is not None:
        cli_overrides["request"]["output_len"] = args.output_len
    if args.num_samples is not None:
        cli_overrides["request"]["num_samples"] = args.num_samples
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
    if args.output_metrics is not None:
        cli_overrides["output"]["output_metrics"] = args.output_metrics
    if args.observability_jsonl is not None:
        cli_overrides["output"]["observability_jsonl"] = args.observability_jsonl
    if args.observability_append is not None:
        cli_overrides["output"]["observability_append"] = args.observability_append
    if args.cache_policy is not None:
        cli_overrides["extra"]["cache_policy"] = args.cache_policy
    if args.schedule_policy is not None:
        cli_overrides["extra"]["schedule_policy"] = args.schedule_policy
    if args.route_allow_cold_start is not None:
        cli_overrides["extra"]["route_allow_cold_start"] = args.route_allow_cold_start
    if args.route_latency_sensitive is not None:
        cli_overrides["extra"]["route_latency_sensitive"] = args.route_latency_sensitive
    if args.route_preferred_engines is not None:
        cli_overrides["extra"]["route_preferred_engines"] = args.route_preferred_engines
    if args.route_prefix_reuse_ratio is not None:
        cli_overrides["extra"]["route_prefix_reuse_ratio"] = args.route_prefix_reuse_ratio

    try:
        resolved = resolve_inference_config(
            config_path=args.config,
            profile_name=args.profile,
            cli_overrides=cli_overrides,
        )
    except ConfigError as exc:
        parser.error(str(exc))

    config: InferenceRuntimeConfig = build_inference_runtime_config(resolved)
    reset_observability()
    configure_jsonl_exporter(
        resolved.output["observability_jsonl"],
        append=bool(resolved.output["observability_append"]),
    )
    record_run_context(
        tool="infer",
        config_profile=resolved.profile_name,
        config_path=str(resolved.config_path),
        framework=config.framework,
        preset=config.preset,
    )

    try:
        if resolved.request["dataset_path"]:
            requests = prepare_requests(
                dataset_path=resolved.request["dataset_path"],
                num_samples=resolved.request["num_samples"],
            )
        else:
            requests = prepare_requests(
                input_len=resolved.request["input_len"],
                output_len=resolved.request["output_len"],
                num_samples=resolved.request["num_samples"],
            )

        normalized = [
            InferenceRequest(
                prompt=req.prompt,
                input_len=req.input_len,
                output_len=req.output_len,
                metadata=dict(req.metadata or {}),
                request_id=req.request_id,
                priority=req.priority,
                timeout_s=config.request_timeout_s if config.request_timeout_s is not None else req.timeout_s,
            )
            for req in requests
        ]

        execution_config, route_decision = route_inference_runtime_config(config, normalized)
        if route_decision is not None:
            record_run_context(
                tool="infer",
                config_profile=resolved.profile_name,
                config_path=str(resolved.config_path),
                framework=execution_config.framework,
                preset=execution_config.preset,
                routeinfra_engine=route_decision.engine,
                routeinfra_backend=route_decision.inference_backend,
                routeinfra_operator=route_decision.operator,
            )
            if args.route_receipt:
                receipt_path = Path(args.route_receipt)
                receipt_path.parent.mkdir(parents=True, exist_ok=True)
                receipt_path.write_text(
                    json.dumps(route_decision.receipt, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

        engine = create_engine(execution_config)
        engine.setup()
        maybe_warmup_engine(engine, normalized)

        try:
            result = engine.generate(normalized)
        finally:
            engine.teardown()

        elapsed = result.elapsed_time
        throughput = len(result.outputs) / elapsed if elapsed > 0 else 0.0
        tokens_per_second = (
            (sum(result.input_tokens) + sum(result.output_tokens)) / elapsed if elapsed > 0 else 0.0
        )
        print("RouteInfra inference complete" if route_decision is not None else "Inference complete")
        print(f"  config_profile: {resolved.profile_name}")
        print(f"  config_path: {resolved.config_path}")
        print(f"  framework: {execution_config.framework}")
        print(f"  preset: {execution_config.preset}")
        if route_decision is not None:
            print(f"  route_engine: {route_decision.engine}")
            print(f"  route_backend: {route_decision.inference_backend}")
            print(f"  route_operator: {route_decision.operator}")
        print(f"  elapsed_time_s: {elapsed:.3f}")
        print(f"  throughput_req_per_s: {throughput:.2f}")
        print(f"  tokens_per_second: {tokens_per_second:.2f}")
        if result.metadata:
            print(f"  execution_mode: {result.metadata.get('execution_mode')}")
            print(f"  cache_policy: {result.metadata.get('cache_policy')}")
        request_metrics_summary = summarize_request_metrics(result.request_metrics)
        for item in result.request_metrics:
            record_request_observability(request_metrics=item, request_id=item.request_id)
        exporter_snapshot = export_observability_snapshot("infer_result")

        if resolved.output["output_metrics"]:
            payload = {
                "framework": execution_config.framework,
                "preset": execution_config.preset,
                "routeinfra": route_decision.to_dict() if route_decision is not None else None,
                "config_contract": {
                    "schema_version": resolved.schema_version,
                    "profile_name": resolved.profile_name,
                    "config_path": str(resolved.config_path),
                    "values": resolved.values,
                },
                "elapsed_time_s": elapsed,
                "throughput_req_per_s": throughput,
                "tokens_per_second": tokens_per_second,
                "metadata": result.metadata,
                "request_metrics_summary": request_metrics_summary,
                "observability": exporter_snapshot or snapshot_observability(),
                "request_metrics": [item.to_dict() for item in result.request_metrics],
            }
            with open(resolved.output["output_metrics"], "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2)
    finally:
        close_observability_exporter()
    return 0


if __name__ == "__main__":
    sys.exit(main())
