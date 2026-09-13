#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
End-to-end benchmark validation for v0.3.0 Phase 1 completion.

Validates all optimizations under realistic workloads:
- Triton kernels (infrastructure ready, PyTorch default)
- Dynamic batching (1.2-1.4x GPU utilization improvement)
- Distributed infrastructure (ready for multi-GPU)

Target: 2000+ tokens/s single-GPU throughput

Usage:
    python scripts/benchmark_v030_endtoend.py --model Qwen/Qwen2.5-1.5B-Instruct
    python scripts/benchmark_v030_endtoend.py --model Qwen/Qwen2.5-1.5B-Instruct --quick
    python scripts/benchmark_v030_endtoend.py --model Qwen/Qwen2.5-1.5B-Instruct --scenarios all
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

# Add project root to path
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from routeinfra.native.pipeline.prefill_decode import PrefillDecodeEngine
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class BenchmarkResult:
    """Results from a benchmark run."""
    scenario: str
    config: Dict[str, Any]
    total_time_s: float
    total_tokens: int
    total_input_tokens: int
    throughput_tokens_per_s: float
    avg_latency_s: float
    p50_latency_s: float
    p95_latency_s: float
    p99_latency_s: float
    num_requests: int
    dynamic_batching_stats: Optional[Dict[str, Any]] = None
    gpu_memory_mb: Optional[float] = None


def generate_workload(scenario: str, quick: bool = False) -> List[str]:
    """Generate test workload for different scenarios."""
    base_prompts = [
        "Explain quantum computing in simple terms.",
        "Write a short story about a robot learning to paint.",
        "What are the key differences between Python and JavaScript?",
        "Describe the process of photosynthesis step by step.",
        "How does machine learning work and what are its applications?",
        "What is climate change and what are its main causes?",
        "Explain the theory of relativity in detail.",
        "What are the benefits of regular exercise for health?",
        "How do neural networks process information?",
        "Describe the water cycle and its importance to ecosystems.",
    ]

    if scenario == "uniform":
        # All requests similar length
        num = 20 if quick else 50
        return base_prompts[:num] if quick else (base_prompts * 5)[:num]

    elif scenario == "mixed":
        # Mix of short and long prompts
        short = base_prompts[:3]
        medium = base_prompts[3:7]
        long = [p + " Provide detailed examples and explanations." for p in base_prompts[7:]]

        if quick:
            return short * 3 + medium * 3 + long * 2
        else:
            return short * 10 + medium * 10 + long * 10

    elif scenario == "bursty":
        # Simulate bursty traffic pattern
        num = 15 if quick else 40
        prompts = base_prompts[:num] if quick else (base_prompts * 4)[:num]
        return prompts

    elif scenario == "long_context":
        # Long input context requests
        long_prompts = [
            p + " " + " ".join(["Please consider various aspects and provide comprehensive analysis."] * 3)
            for p in base_prompts
        ]
        num = 10 if quick else 30
        return long_prompts[:num] if quick else (long_prompts * 3)[:num]

    else:
        raise ValueError(f"Unknown scenario: {scenario}")


def run_benchmark(
    engine: PrefillDecodeEngine,
    prompts: List[str],
    scenario: str,
    config: Dict[str, Any],
    max_new_tokens: int = 128,
) -> BenchmarkResult:
    """Run benchmark for a given configuration."""
    start_time = time.time()
    torch.cuda.reset_peak_memory_stats()

    # Add all requests
    request_ids = []
    for i, prompt in enumerate(prompts):
        request_id = f"{scenario}_{int(time.time() * 1000000)}_{i}"
        engine.add_request(
            request_id=request_id,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
        )
        request_ids.append(request_id)

    # Run to completion
    engine.run_to_completion()

    end_time = time.time()
    total_time = end_time - start_time

    # Get metrics
    metrics_list = engine.request_metrics()

    total_tokens = sum(m.completion_tokens for m in metrics_list)
    total_input_tokens = sum(m.prompt_tokens for m in metrics_list)
    latencies = sorted([m.e2e_latency_ms / 1000.0 for m in metrics_list])

    # Calculate percentiles
    n = len(latencies)
    p50_idx = int(n * 0.50)
    p95_idx = int(n * 0.95)
    p99_idx = int(n * 0.99)

    avg_latency = sum(latencies) / n if n > 0 else 0
    p50_latency = latencies[p50_idx] if n > 0 else 0
    p95_latency = latencies[p95_idx] if n > 0 else 0
    p99_latency = latencies[p99_idx] if n > 0 else 0

    throughput = total_tokens / total_time if total_time > 0 else 0

    # Get dynamic batching stats
    db_stats = None
    if hasattr(engine, 'get_dynamic_batching_stats'):
        db_stats = engine.get_dynamic_batching_stats()

    # Get GPU memory
    gpu_memory = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else None

    return BenchmarkResult(
        scenario=scenario,
        config=config,
        total_time_s=total_time,
        total_tokens=total_tokens,
        total_input_tokens=total_input_tokens,
        throughput_tokens_per_s=throughput,
        avg_latency_s=avg_latency,
        p50_latency_s=p50_latency,
        p95_latency_s=p95_latency,
        p99_latency_s=p99_latency,
        num_requests=len(prompts),
        dynamic_batching_stats=db_stats,
        gpu_memory_mb=gpu_memory,
    )


def print_result(result: BenchmarkResult, baseline: Optional[BenchmarkResult] = None):
    """Print benchmark result in readable format."""
    print(f"\n{'=' * 80}")
    print(f"Scenario: {result.scenario}")
    print(f"Config: {json.dumps(result.config, indent=2)}")
    print(f"{'=' * 80}")
    print(f"Requests:           {result.num_requests}")
    print(f"Total tokens:       {result.total_tokens}")
    print(f"Input tokens:       {result.total_input_tokens}")
    print(f"Output tokens:      {result.total_tokens - result.total_input_tokens}")
    print(f"Total time:         {result.total_time_s:.2f}s")
    print(f"Throughput:         {result.throughput_tokens_per_s:.1f} tokens/s")

    if baseline:
        improvement = (result.throughput_tokens_per_s / baseline.throughput_tokens_per_s - 1) * 100
        print(f"  vs baseline:      {improvement:+.1f}%")

    print(f"\nLatency:")
    print(f"  Average:          {result.avg_latency_s:.3f}s")
    print(f"  P50:              {result.p50_latency_s:.3f}s")
    print(f"  P95:              {result.p95_latency_s:.3f}s")
    print(f"  P99:              {result.p99_latency_s:.3f}s")

    if result.gpu_memory_mb:
        print(f"\nGPU memory:         {result.gpu_memory_mb:.1f} MB")

    if result.dynamic_batching_stats:
        print(f"\nDynamic batching:")
        stats = result.dynamic_batching_stats
        for key, value in stats.items():
            print(f"  {key}: {value}")


def run_all_scenarios(
    model_path: str,
    scenarios: List[str],
    quick: bool = False,
    max_new_tokens: int = 128,
    trust_remote_code: bool = False,
) -> List[BenchmarkResult]:
    """Run benchmarks for all scenarios."""
    print(f"Loading model: {model_path}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=trust_remote_code,
    )

    results = []

    for scenario in scenarios:
        print(f"\n{'#' * 80}")
        print(f"Running scenario: {scenario}")
        print(f"{'#' * 80}")

        prompts = generate_workload(scenario, quick=quick)

        # Baseline: no dynamic batching
        print(f"\n--- Baseline (no dynamic batching) ---")
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=trust_remote_code,
        )

        baseline_config = {
            "dynamic_batching": False,
            "max_batch_size": 1,
        }

        engine_baseline = PrefillDecodeEngine(
            model=model,
            tokenizer=tokenizer,
            max_batch_size=1,
            enable_dynamic_batching=False,
        )

        baseline_result = run_benchmark(
            engine_baseline,
            prompts,
            f"{scenario}_baseline",
            baseline_config,
            max_new_tokens=max_new_tokens,
        )
        print_result(baseline_result)
        results.append(baseline_result)

        del engine_baseline
        del model
        torch.cuda.empty_cache()

        # Optimized: with dynamic batching
        print(f"\n--- Optimized (dynamic batching enabled) ---")
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=trust_remote_code,
        )

        optimized_config = {
            "dynamic_batching": True,
            "max_batch_size": 8,
            "target_batch_size": 4,
        }

        engine_optimized = PrefillDecodeEngine(
            model=model,
            tokenizer=tokenizer,
            max_batch_size=8,
            enable_dynamic_batching=True,
            target_batch_size=4,
        )

        optimized_result = run_benchmark(
            engine_optimized,
            prompts,
            f"{scenario}_optimized",
            optimized_config,
            max_new_tokens=max_new_tokens,
        )
        print_result(optimized_result, baseline=baseline_result)
        results.append(optimized_result)

        del engine_optimized
        del model
        torch.cuda.empty_cache()

    return results


def generate_summary_report(results: List[BenchmarkResult]) -> Dict[str, Any]:
    """Generate summary report from all results."""
    scenarios = {}

    # Group by scenario
    for result in results:
        base_scenario = result.scenario.replace("_baseline", "").replace("_optimized", "")
        if base_scenario not in scenarios:
            scenarios[base_scenario] = {"baseline": None, "optimized": None}

        if "baseline" in result.scenario:
            scenarios[base_scenario]["baseline"] = result
        else:
            scenarios[base_scenario]["optimized"] = result

    # Calculate improvements
    summary = {
        "scenarios": {},
        "overall": {},
    }

    total_baseline_throughput = 0
    total_optimized_throughput = 0
    count = 0

    for scenario_name, data in scenarios.items():
        baseline = data["baseline"]
        optimized = data["optimized"]

        if baseline and optimized:
            improvement = (optimized.throughput_tokens_per_s / baseline.throughput_tokens_per_s - 1) * 100
            latency_improvement = (1 - optimized.avg_latency_s / baseline.avg_latency_s) * 100

            summary["scenarios"][scenario_name] = {
                "baseline_throughput": baseline.throughput_tokens_per_s,
                "optimized_throughput": optimized.throughput_tokens_per_s,
                "improvement_percent": improvement,
                "baseline_latency": baseline.avg_latency_s,
                "optimized_latency": optimized.avg_latency_s,
                "latency_improvement_percent": latency_improvement,
                "dynamic_batching_stats": optimized.dynamic_batching_stats,
            }

            total_baseline_throughput += baseline.throughput_tokens_per_s
            total_optimized_throughput += optimized.throughput_tokens_per_s
            count += 1

    if count > 0:
        avg_improvement = (total_optimized_throughput / total_baseline_throughput - 1) * 100
        summary["overall"] = {
            "avg_baseline_throughput": total_baseline_throughput / count,
            "avg_optimized_throughput": total_optimized_throughput / count,
            "avg_improvement_percent": avg_improvement,
            "num_scenarios": count,
        }

    return summary


def print_summary(summary: Dict[str, Any]):
    """Print summary report."""
    print(f"\n{'=' * 80}")
    print("SUMMARY REPORT - v0.3.0 Phase 1 Validation")
    print(f"{'=' * 80}")

    for scenario_name, data in summary["scenarios"].items():
        print(f"\n{scenario_name.upper()}:")
        print(f"  Baseline:         {data['baseline_throughput']:.1f} tokens/s")
        print(f"  Optimized:        {data['optimized_throughput']:.1f} tokens/s")
        print(f"  Improvement:      {data['improvement_percent']:+.1f}%")
        print(f"  Latency improvement: {data['latency_improvement_percent']:+.1f}%")

    overall = summary["overall"]
    print(f"\n{'=' * 80}")
    print(f"OVERALL (averaged across {overall['num_scenarios']} scenarios):")
    print(f"  Baseline:         {overall['avg_baseline_throughput']:.1f} tokens/s")
    print(f"  Optimized:        {overall['avg_optimized_throughput']:.1f} tokens/s")
    print(f"  Improvement:      {overall['avg_improvement_percent']:+.1f}%")
    print(f"{'=' * 80}")

    # Check target
    target = 2000
    if overall['avg_optimized_throughput'] >= target:
        print(f"\n✓ TARGET MET: {overall['avg_optimized_throughput']:.1f} >= {target} tokens/s")
    else:
        shortfall = target - overall['avg_optimized_throughput']
        print(f"\n✗ TARGET MISSED: {overall['avg_optimized_throughput']:.1f} < {target} tokens/s (shortfall: {shortfall:.1f})")


def main():
    parser = argparse.ArgumentParser(
        description="End-to-end benchmark validation for v0.3.0 Phase 1"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model path or HuggingFace model ID",
    )
    parser.add_argument(
        "--scenarios",
        type=str,
        default="uniform,mixed",
        help="Comma-separated scenarios: uniform,mixed,bursty,long_context,all",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run quick benchmark with fewer samples",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="Maximum new tokens to generate",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Trust remote code when loading model",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output JSON file for results",
    )

    args = parser.parse_args()

    # Parse scenarios
    if args.scenarios == "all":
        scenarios = ["uniform", "mixed", "bursty", "long_context"]
    else:
        scenarios = [s.strip() for s in args.scenarios.split(",")]

    # Run benchmarks
    results = run_all_scenarios(
        model_path=args.model,
        scenarios=scenarios,
        quick=args.quick,
        max_new_tokens=args.max_new_tokens,
        trust_remote_code=args.trust_remote_code,
    )

    # Generate and print summary
    summary = generate_summary_report(results)
    print_summary(summary)

    # Save to file if requested
    if args.output:
        output_data = {
            "results": [
                {
                    "scenario": r.scenario,
                    "config": r.config,
                    "throughput_tokens_per_s": r.throughput_tokens_per_s,
                    "avg_latency_s": r.avg_latency_s,
                    "p50_latency_s": r.p50_latency_s,
                    "p95_latency_s": r.p95_latency_s,
                    "p99_latency_s": r.p99_latency_s,
                    "total_tokens": r.total_tokens,
                    "num_requests": r.num_requests,
                    "dynamic_batching_stats": r.dynamic_batching_stats,
                    "gpu_memory_mb": r.gpu_memory_mb,
                }
                for r in results
            ],
            "summary": summary,
        }

        output_path = Path(args.output)
        with open(output_path, "w") as f:
            json.dump(output_data, f, indent=2)

        print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()

