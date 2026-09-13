#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Benchmark script for dynamic batching feature.

Tests performance with and without dynamic batching to validate the
1.2-1.4x GPU utilization improvement target for v0.3.0 Week 3.

Usage:
    python scripts/benchmark_dynamic_batching.py --model Qwen/Qwen2.5-1.5B-Instruct
    python scripts/benchmark_dynamic_batching.py --model Qwen/Qwen2.5-1.5B-Instruct --quick
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

# Add project root to path
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from routeinfra.native.pipeline.prefill_decode import PrefillDecodeEngine
from transformers import AutoModelForCausalLM, AutoTokenizer


def generate_test_prompts(num_prompts: int = 10) -> List[str]:
    """Generate test prompts of varying lengths."""
    prompts = [
        "Explain quantum computing in simple terms.",
        "Write a short story about a robot learning to paint.",
        "What are the key differences between Python and JavaScript?",
        "Describe the process of photosynthesis.",
        "How does machine learning work?",
        "What is the capital of France and why is it significant?",
        "Explain the theory of relativity.",
        "What are the benefits of exercise?",
        "How do neural networks learn?",
        "What is climate change and what causes it?",
    ]
    # Repeat to get desired number
    result = []
    while len(result) < num_prompts:
        result.extend(prompts)
    return result[:num_prompts]


def run_inference_batch(
    engine: PrefillDecodeEngine,
    prompts: List[str],
    tokenizer: Any,
    max_new_tokens: int = 128,
) -> Dict[str, float]:
    """Run inference on a batch of prompts and collect metrics."""
    start_time = time.time()

    # Add all requests to the engine
    request_ids = []
    for i, prompt in enumerate(prompts):
        request_id = f"req_{int(time.time() * 1000000)}_{i}"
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

    # Get request metrics
    metrics_list = engine.request_metrics()

    total_tokens = sum(m.completion_tokens for m in metrics_list)
    total_input_tokens = sum(m.prompt_tokens for m in metrics_list)
    latencies = [m.e2e_latency_ms / 1000.0 for m in metrics_list]  # Convert to seconds
    avg_latency = sum(latencies) / len(latencies) if latencies else 0

    # Calculate throughput
    throughput = total_tokens / total_time if total_time > 0 else 0

    # Get dynamic batching stats if available
    stats = {}
    if hasattr(engine, 'get_dynamic_batching_stats'):
        stats = engine.get_dynamic_batching_stats()

    return {
        "total_time_s": total_time,
        "total_tokens": total_tokens,
        "total_input_tokens": total_input_tokens,
        "throughput_tokens_per_s": throughput,
        "avg_latency_s": avg_latency,
        "num_requests": len(prompts),
        "dynamic_batching_stats": stats,
    }


def run_benchmark(
    model_path: str,
    num_prompts: int = 10,
    max_new_tokens: int = 128,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Run benchmark comparing with and without dynamic batching."""
    print(f"Loading model: {model_path}")

    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.float16,
        device_map=device,
        trust_remote_code=True,
    )

    # Generate test prompts
    prompts = generate_test_prompts(num_prompts)
    print(f"Generated {len(prompts)} test prompts")

    results = {}

    # Baseline: Without dynamic batching
    print("\n=== Running baseline (without dynamic batching) ===")
    engine_baseline = PrefillDecodeEngine(
        model=model,
        tokenizer=tokenizer,
        enable_dynamic_batching=False,
    )

    # Warmup
    print("Warming up...")
    warmup_prompts = prompts[:2]
    run_inference_batch(engine_baseline, warmup_prompts, tokenizer, max_new_tokens)

    # Actual benchmark
    print("Running benchmark...")
    baseline_metrics = run_inference_batch(
        engine_baseline, prompts, tokenizer, max_new_tokens
    )
    results["baseline"] = baseline_metrics

    print(f"Baseline throughput: {baseline_metrics['throughput_tokens_per_s']:.2f} tokens/s")
    print(f"Baseline avg latency: {baseline_metrics['avg_latency_s']:.3f}s")

    # Cleanup
    del engine_baseline
    torch.cuda.empty_cache()
    time.sleep(2)

    # With dynamic batching
    print("\n=== Running with dynamic batching ===")
    engine_dynamic = PrefillDecodeEngine(
        model=model,
        tokenizer=tokenizer,
        enable_dynamic_batching=True,
        dynamic_batching_config={
            'target_util': 0.70,
            'tolerance': 0.10,
            'adjustment_interval': 1.0,
            'min_prefill_tokens': 2048,
            'max_prefill_tokens': 8192,
            'min_decode_batch_size': 64,
            'max_decode_batch_size': 256,
        }
    )

    # Warmup
    print("Warming up...")
    run_inference_batch(engine_dynamic, warmup_prompts, tokenizer, max_new_tokens)

    # Actual benchmark
    print("Running benchmark...")
    dynamic_metrics = run_inference_batch(
        engine_dynamic, prompts, tokenizer, max_new_tokens
    )
    results["dynamic_batching"] = dynamic_metrics

    print(f"Dynamic batching throughput: {dynamic_metrics['throughput_tokens_per_s']:.2f} tokens/s")
    print(f"Dynamic batching avg latency: {dynamic_metrics['avg_latency_s']:.3f}s")

    if dynamic_metrics.get('dynamic_batching_stats'):
        stats = dynamic_metrics['dynamic_batching_stats']
        print(f"Avg GPU utilization: {stats.get('avg_gpu_utilization', 0):.1%}")
        print(f"Total adjustments: {stats.get('total_adjustments', 0)}")

    # Calculate improvement
    speedup = (
        dynamic_metrics['throughput_tokens_per_s'] / baseline_metrics['throughput_tokens_per_s']
        if baseline_metrics['throughput_tokens_per_s'] > 0
        else 0
    )
    results["speedup"] = speedup

    print(f"\n=== Results ===")
    print(f"Speedup: {speedup:.2f}x")
    print(f"Target: 1.2-1.4x")
    print(f"Status: {'✅ PASS' if speedup >= 1.2 else '❌ FAIL'}")

    # Cleanup
    del engine_dynamic
    torch.cuda.empty_cache()

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark dynamic batching feature")
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="Model path or HuggingFace model ID",
    )
    parser.add_argument(
        "--num-prompts",
        type=int,
        default=10,
        help="Number of prompts to test (default: 10)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="Maximum new tokens to generate (default: 128)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run on (default: cuda)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick mode: use fewer prompts for faster testing",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file for results",
    )

    args = parser.parse_args()

    if args.quick:
        args.num_prompts = 5
        args.max_new_tokens = 64
        print("Quick mode enabled: using 5 prompts, 64 max tokens")

    # Check CUDA availability
    if args.device == "cuda" and not torch.cuda.is_available():
        print("ERROR: CUDA not available")
        return 1

    try:
        results = run_benchmark(
            model_path=args.model,
            num_prompts=args.num_prompts,
            max_new_tokens=args.max_new_tokens,
            device=args.device,
        )

        # Save results if output file specified
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\nResults saved to: {output_path}")

        # Return exit code based on success
        speedup = results.get("speedup", 0)
        return 0 if speedup >= 1.2 else 1

    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
