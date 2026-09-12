#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""
CLI tool for generating Capability Receipts for external engines.

Usage:
    python -m routeinfra.tools.cli_generate_receipt \
        --engine vllm \
        --model Qwen/Qwen2.5-1.5B-Instruct \
        --device cuda:0 \
        --port 8000 \
        --output receipt.json
"""

import argparse
import sys
from pathlib import Path

from routeinfra.tools.generate_receipt import (
    ReceiptGenerationConfig,
    generate_capability_receipt,
    save_receipt_to_file,
)
from routeinfra.contracts import CapabilityState


def main():
    parser = argparse.ArgumentParser(
        description="Generate Capability Receipt for external LLM engines"
    )
    parser.add_argument(
        "--engine",
        required=True,
        choices=["vllm", "sglang"],
        help="Engine type (vllm or sglang)",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="HuggingFace model ID (e.g., Qwen/Qwen2.5-1.5B-Instruct)",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Device to run on (e.g., cuda:0, cpu)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port for engine server (default: 8000)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Timeout in seconds (default: 120)",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output path for receipt JSON file",
    )
    parser.add_argument(
        "--prompt",
        default="Hello, world!",
        help="Smoke test prompt (default: 'Hello, world!')",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=10,
        help="Max tokens for smoke test (default: 10)",
    )

    args = parser.parse_args()

    # Create config
    config = ReceiptGenerationConfig(
        engine=args.engine,
        model_id=args.model,
        device=args.device,
        port=args.port,
        timeout_s=args.timeout,
        smoke_test_prompt=args.prompt,
        smoke_test_max_tokens=args.max_tokens,
    )

    print(f"Generating capability receipt for {args.engine}...")
    print(f"  Model: {args.model}")
    print(f"  Device: {args.device}")
    print(f"  Port: {args.port}")
    print()

    # Generate receipt
    receipt = generate_capability_receipt(config)

    # Save to file
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_receipt_to_file(receipt, str(output_path))

    # Print result
    if receipt.state == CapabilityState.VERIFIED:
        print("✅ Receipt generation SUCCESSFUL")
        print(f"   Receipt ID: {receipt.receipt_id}")
        print(f"   Node ID: {receipt.node_id}")
        print(f"   State: {receipt.state.value}")
        print(f"   Checks: {receipt.checks}")
        if receipt.metrics:
            print(f"   Metrics: {dict(receipt.metrics)}")
        print(f"\nReceipt saved to: {output_path}")
        return 0
    else:
        print("❌ Receipt generation FAILED")
        print(f"   Receipt ID: {receipt.receipt_id}")
        print(f"   Node ID: {receipt.node_id}")
        print(f"   State: {receipt.state.value}")
        if receipt.failure_code:
            print(f"   Failure Code: {receipt.failure_code.value}")
        if receipt.failure_detail:
            print(f"   Failure Detail: {receipt.failure_detail}")
        print(f"\nReceipt saved to: {output_path}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
