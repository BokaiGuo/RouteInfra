#!/usr/bin/env python3
"""
Validate request batching implementation performance.

This script tests the FusionInfer engine with different batch sizes to verify
that the batching implementation actually improves throughput.

Usage:
    python scripts/validate_batching.py --model Qwen/Qwen2.5-1.5B-Instruct
"""

import argparse
import time
from typing import List, Dict, Any
import torch

from routeinfra.core.engines.fusion_infer import FusionInferEngine
from routeinfra.core.data import InferenceRequest


def run_single_request_test(engine: FusionInferEngine, prompt: str, max_tokens: int = 50) -> Dict[str, Any]:
    """Test with a single request."""
    start = time.perf_counter()

    request = InferenceRequest(
        request_id="single_test",
        prompt=prompt,
        input_len=len(prompt.split()),
        output_len=max_tokens,
    )

    result = engine.generate([request])
    elapsed = time.perf_counter() - start

    tokens_generated = max_tokens
    throughput = tokens_generated / elapsed if elapsed > 0 else 0

    return {
        "num_requests": 1,
        "tokens_generated": tokens_generated,
        "elapsed_time": elapsed,
        "throughput": throughput,
    }


def run_batch_test(engine: FusionInferEngine, prompts: List[str], max_tokens: int = 50) -> Dict[str, Any]:
    """Test with multiple concurrent requests."""
    start = time.perf_counter()

    requests = [
        InferenceRequest(
            request_id=f"batch_test_{i}",
            prompt=prompt,
            input_len=len(prompt.split()),
            output_len=max_tokens,
        )
        for i, prompt in enumerate(prompts)
    ]

    # Submit all requests as a batch
    results = engine.generate(requests)

    elapsed = time.perf_counter() - start

    total_tokens = len(prompts) * max_tokens
    throughput = total_tokens / elapsed if elapsed > 0 else 0

    return {
        "num_requests": len(prompts),
        "tokens_generated": total_tokens,
        "elapsed_time": elapsed,
        "throughput": throughput,
    }


def main():
    parser = argparse.ArgumentParser(description="Validate request batching performance")
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="Model to test",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=50,
        help="Max tokens to generate per request",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use",
    )
    args = parser.parse_args()

    print(f"Validating batching performance for {args.model}")
    print(f"Device: {args.device}")
    print("=" * 80)

    # Initialize engine
    print("\nInitializing FusionInfer engine...")
    from routeinfra.core.engines.base import EngineRunConfig

    config = EngineRunConfig(
        engine="fusion_infer",
        model_path=args.model,
        device=args.device,
        trust_remote_code=True,
    )
    engine = FusionInferEngine(config)
    engine.load_tokenizer()
    engine.load_model()
    print("✅ Engine initialized")

    # Test prompts
    prompts = [
        "What is the capital of France?",
        "Explain quantum computing in simple terms.",
        "Write a Python function to sort a list.",
        "What are the benefits of exercise?",
        "Describe the water cycle.",
        "How does photosynthesis work?",
        "What is machine learning?",
        "Explain the theory of relativity.",
    ]

    # Test 1: Single request baseline
    print("\n" + "=" * 80)
    print("TEST 1: Single Request Baseline")
    print("=" * 80)
    result_single = run_single_request_test(engine, prompts[0], args.max_tokens)
    print(f"Requests: {result_single['num_requests']}")
    print(f"Tokens: {result_single['tokens_generated']}")
    print(f"Time: {result_single['elapsed_time']:.3f}s")
    print(f"Throughput: {result_single['throughput']:.1f} tokens/s")

    # Test 2: Batch of 2 requests
    print("\n" + "=" * 80)
    print("TEST 2: Batch of 2 Requests")
    print("=" * 80)
    result_batch2 = run_batch_test(engine, prompts[:2], args.max_tokens)
    print(f"Requests: {result_batch2['num_requests']}")
    print(f"Tokens: {result_batch2['tokens_generated']}")
    print(f"Time: {result_batch2['elapsed_time']:.3f}s")
    print(f"Throughput: {result_batch2['throughput']:.1f} tokens/s")
    speedup_2 = result_batch2['throughput'] / result_single['throughput']
    print(f"Speedup vs single: {speedup_2:.2f}x")

    # Test 3: Batch of 4 requests
    print("\n" + "=" * 80)
    print("TEST 3: Batch of 4 Requests")
    print("=" * 80)
    result_batch4 = run_batch_test(engine, prompts[:4], args.max_tokens)
    print(f"Requests: {result_batch4['num_requests']}")
    print(f"Tokens: {result_batch4['tokens_generated']}")
    print(f"Time: {result_batch4['elapsed_time']:.3f}s")
    print(f"Throughput: {result_batch4['throughput']:.1f} tokens/s")
    speedup_4 = result_batch4['throughput'] / result_single['throughput']
    print(f"Speedup vs single: {speedup_4:.2f}x")

    # Test 4: Batch of 8 requests
    print("\n" + "=" * 80)
    print("TEST 4: Batch of 8 Requests")
    print("=" * 80)
    result_batch8 = run_batch_test(engine, prompts[:8], args.max_tokens)
    print(f"Requests: {result_batch8['num_requests']}")
    print(f"Tokens: {result_batch8['tokens_generated']}")
    print(f"Time: {result_batch8['elapsed_time']:.3f}s")
    print(f"Throughput: {result_batch8['throughput']:.1f} tokens/s")
    speedup_8 = result_batch8['throughput'] / result_single['throughput']
    print(f"Speedup vs single: {speedup_8:.2f}x")

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY: Batching Performance Validation")
    print("=" * 80)
    print(f"{'Batch Size':<15} {'Throughput (tok/s)':<20} {'Speedup':<15} {'Status'}")
    print("-" * 80)

    print(f"{'1 (baseline)':<15} {result_single['throughput']:<20.1f} {'1.00x':<15} {'✅'}")

    status_2 = "✅ GOOD" if speedup_2 >= 1.5 else "⚠️  WEAK" if speedup_2 >= 1.2 else "❌ FAIL"
    print(f"{'2':<15} {result_batch2['throughput']:<20.1f} {f'{speedup_2:.2f}x':<15} {status_2}")

    status_4 = "✅ GOOD" if speedup_4 >= 2.0 else "⚠️  WEAK" if speedup_4 >= 1.5 else "❌ FAIL"
    print(f"{'4':<15} {result_batch4['throughput']:<20.1f} {f'{speedup_4:.2f}x':<15} {status_4}")

    status_8 = "✅ GOOD" if speedup_8 >= 2.5 else "⚠️  WEAK" if speedup_8 >= 2.0 else "❌ FAIL"
    print(f"{'8':<15} {result_batch8['throughput']:<20.1f} {f'{speedup_8:.2f}x':<15} {status_8}")

    print("\n" + "=" * 80)
    print("Expected Results:")
    print("  - Batch size 2: 1.5-2x speedup")
    print("  - Batch size 4: 2.0-2.5x speedup")
    print("  - Batch size 8: 2.5-3x speedup")
    print("\nNote: Actual speedup depends on model size, prompt length, and hardware.")
    print("=" * 80)

    # Overall verdict
    if speedup_8 >= 2.5 and speedup_4 >= 2.0:
        print("\n✅ BATCHING VALIDATION: PASSED")
        print("Request batching is working correctly and provides significant speedup.")
        return 0
    elif speedup_8 >= 2.0 and speedup_4 >= 1.5:
        print("\n⚠️  BATCHING VALIDATION: WEAK")
        print("Request batching provides some speedup but below expectations.")
        print("Consider investigating batching efficiency and padding overhead.")
        return 1
    else:
        print("\n❌ BATCHING VALIDATION: FAILED")
        print("Request batching is not providing expected speedup.")
        print("Please review the implementation in prefill_decode.py.")
        return 2


if __name__ == "__main__":
    exit(main())
