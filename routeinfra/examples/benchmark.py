# SPDX-License-Identifier: Apache-2.0
"""Benchmark CLI for the FusionInfer research framework."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from routeinfra.benchmark import BenchmarkCase, run_benchmark_suite
from routeinfra.core.config import ConfigError, resolve_benchmark_config
from routeinfra.core.observability import close_observability_exporter, configure_jsonl_exporter
from routeinfra.core.presets import framework_choices, preset_choices


def _parse_csv_list(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="RouteInfra benchmark harness")
    def _json_object_arg(raw: str) -> dict[str, object]:
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise argparse.ArgumentTypeError("需为合法 JSON 对象") from exc
        if not isinstance(value, dict):
            raise argparse.ArgumentTypeError("需为 JSON 对象")
        return dict(value)

    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--profile", type=str, default=None, help=f"Built-in profiles: {', '.join(preset_choices())}")
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--tokenizer-path", default=None)
    parser.add_argument("--framework", default=None, choices=framework_choices())
    parser.add_argument("--preset", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--input-len", type=int, default=None)
    parser.add_argument("--output-len", type=int, default=None)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--concurrency", default=None, help="Comma-separated batch sizes")
    parser.add_argument(
        "--cache-policies",
        default=None,
        help="Comma-separated cache policies such as local_paged,local_native,local_inmemory,remote_hybrid",
    )
    parser.add_argument(
        "--schedule-policies",
        default=None,
        help="Comma-separated schedule policies",
    )
    parser.add_argument("--remote-kv-endpoint", type=str, default=None)
    parser.add_argument("--remote-kv-model-config-json", type=_json_object_arg, default=None)
    parser.add_argument("--remote-kv-dp-client-id", type=int, default=0)
    parser.add_argument("--max-queue-size", type=int, default=None)
    parser.add_argument("--request-timeout-s", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None, help="Override inference.batch_size in config contract")
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--disable-benchmark-warmup", action="store_true")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--parallel-strategy", type=str, default=None)
    parser.add_argument("--tensor-parallel-size", type=int, default=None)
    parser.add_argument("--pipeline-parallel-size", type=int, default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=None)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--swap-space", type=int, default=None)
    parser.add_argument("--cpu-offload-gb", type=int, default=None)
    parser.add_argument("--compile-backend", type=str, default=None)
    parser.add_argument("--compile-mode", type=str, default=None)
    parser.add_argument("--attn-implementation", type=str, default=None)
    parser.add_argument("--trust-remote-code", dest="trust_remote_code", action="store_true", default=None)
    parser.add_argument("--no-trust-remote-code", dest="trust_remote_code", action="store_false")
    parser.add_argument("--use-compile", dest="use_compile", action="store_true", default=None)
    parser.add_argument("--no-use-compile", dest="use_compile", action="store_false")
    parser.add_argument("--use-amp", dest="use_amp", action="store_true", default=None)
    parser.add_argument("--no-use-amp", dest="use_amp", action="store_false")
    parser.add_argument("--enforce-eager", dest="enforce_eager", action="store_true", default=None)
    parser.add_argument("--no-enforce-eager", dest="enforce_eager", action="store_false")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--observability-jsonl", type=str, default=None)
    parser.add_argument("--observability-append", dest="observability_append", action="store_true", default=None)
    parser.add_argument("--no-observability-append", dest="observability_append", action="store_false")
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
    if args.device is not None:
        cli_overrides["inference"]["device"] = args.device
    if args.dtype is not None:
        cli_overrides["inference"]["dtype"] = args.dtype
    if args.batch_size is not None:
        cli_overrides["inference"]["batch_size"] = args.batch_size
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
    if args.concurrency is not None:
        cli_overrides["benchmark"]["batch_sizes"] = _parse_csv_list(args.concurrency)
    if args.cache_policies is not None:
        cli_overrides["benchmark"]["cache_policies"] = _parse_csv_list(args.cache_policies)
    if args.schedule_policies is not None:
        cli_overrides["benchmark"]["schedule_policies"] = _parse_csv_list(args.schedule_policies)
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
    if args.output_dir is not None:
        cli_overrides["output"]["output_dir"] = args.output_dir
    if args.observability_jsonl is not None:
        cli_overrides["output"]["observability_jsonl"] = args.observability_jsonl
    if args.observability_append is not None:
        cli_overrides["output"]["observability_append"] = args.observability_append

    try:
        resolved = resolve_benchmark_config(
            config_path=args.config,
            profile_name=args.profile,
            cli_overrides=cli_overrides,
        )
    except ConfigError as exc:
        parser.error(str(exc))

    inference = resolved.inference
    request = resolved.request
    benchmark = resolved.benchmark
    parallel = resolved.parallel
    optimization = resolved.optimization
    runtime = resolved.runtime
    output = resolved.output
    extra = resolved.extra
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_dir = Path(output.get("output_dir") or f"benchmark_results/{timestamp}")

    cases: list[BenchmarkCase] = []
    for batch_size in benchmark["batch_sizes"]:
        for cache_policy in benchmark["cache_policies"]:
            for schedule_policy in benchmark["schedule_policies"]:
                case_name = (
                    f"{inference['framework']}_{inference['preset']}_bs{batch_size}_"
                    f"{cache_policy}_{schedule_policy}"
                )
                cases.append(
                    BenchmarkCase(
                        name=case_name,
                        model_path=inference["model_path"],
                        tokenizer_path=inference["tokenizer_path"],
                        config_profile=resolved.profile_name,
                        config_path=str(resolved.config_path),
                        framework=inference["framework"],
                        preset=inference["preset"],
                        dtype=inference["dtype"],
                        device=inference["device"],
                        dataset_path=request["dataset_path"],
                        input_len=request["input_len"],
                        output_len=request["output_len"],
                        num_samples=request["num_samples"],
                        batch_size=batch_size,
                        max_new_tokens=inference["max_new_tokens"],
                        enable_benchmark_warmup=not args.disable_benchmark_warmup,
                        trust_remote_code=inference["trust_remote_code"],
                        temperature=inference["temperature"],
                        top_p=inference["top_p"],
                        parallel_strategy=parallel["parallel_strategy"],
                        tensor_parallel_size=parallel["tensor_parallel_size"],
                        pipeline_parallel_size=parallel["pipeline_parallel_size"],
                        gpu_memory_utilization=parallel["gpu_memory_utilization"],
                        max_model_len=parallel["max_model_len"],
                        swap_space=parallel["swap_space"],
                        cpu_offload_gb=parallel["cpu_offload_gb"],
                        enforce_eager=parallel["enforce_eager"],
                        use_compile=optimization["use_compile"],
                        use_amp=optimization["use_amp"],
                        compile_backend=optimization["compile_backend"],
                        compile_mode=optimization["compile_mode"],
                        attn_implementation=optimization["attn_implementation"],
                        remote_kv_endpoint=runtime["remote_kv_endpoint"],
                        remote_kv_model_config=runtime["remote_kv_model_config"],
                        remote_kv_dp_client_id=args.remote_kv_dp_client_id,
                        max_queue_size=runtime["max_queue_size"],
                        request_timeout_s=runtime["request_timeout_s"],
                        schedule_policy=schedule_policy,
                        cache_policy=cache_policy,
                        extra=extra,
                    )
                )

    configure_jsonl_exporter(
        output.get("observability_jsonl"),
        append=bool(output.get("observability_append")),
    )
    try:
        records = run_benchmark_suite(cases, output_dir=output_dir)
    finally:
        close_observability_exporter()
    print(f"Benchmark cases: {len(records)}")
    print(f"Config profile: {resolved.profile_name}")
    print(f"Config path: {resolved.config_path}")
    print(f"Results directory: {output_dir}")
    if records:
        print(f"Schema version: {records[0].get('schema_version')}")
        print(f"Run ID: {records[0].get('provenance', {}).get('run_id')}")
    for record in records:
        metrics = record["metrics"]
        print(
            f"- {record['case']['name']}: "
            f"TTFT p50={metrics.get('p50_ttft_ms')} ms, "
            f"TPOT p50={metrics.get('p50_tpot_ms')} ms, "
            f"tokens/s={metrics.get('tokens_per_second'):.2f}, "
            f"peak_memory_gb={metrics.get('peak_memory_gb')}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
