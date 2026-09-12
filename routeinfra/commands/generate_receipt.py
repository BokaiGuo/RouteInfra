#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
CLI 工具：为外部引擎生成 Capability Receipt

这是 RouteInfra 证据驱动路由的核心工具：能力必须验证，不能只声明。
"""

import argparse
import logging
import sys
from pathlib import Path

from routeinfra.tools.generate_receipt import (
    ReceiptGenerationConfig,
    generate_capability_receipt,
    save_receipt_to_file,
)
from routeinfra.contracts import ReceiptStatus
from routeinfra.core.logging import setup_logger, parse_log_level

# Version info
__version__ = "0.1.0"


def main():
    parser = argparse.ArgumentParser(
        description="Generate capability receipt for external engines (vLLM, SGLang, Ollama)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate receipt for vLLM with Qwen2.5-1.5B
  %(prog)s --engine vllm --model Qwen/Qwen2.5-1.5B-Instruct --device cuda:0 \\
    --output receipts/vllm_qwen2.5_1.5b_cuda0.json

  # Generate receipt for SGLang
  %(prog)s --engine sglang --model Qwen/Qwen2.5-1.5B-Instruct --device cuda:0 \\
    --output receipts/sglang_qwen2.5_1.5b_cuda0.json

  # Use custom port and timeout
  %(prog)s --engine vllm --model Qwen/Qwen2.5-1.5B-Instruct --device cuda:0 \\
    --port 8888 --timeout 180 --output receipts/vllm_custom.json

This tool implements the evidence-driven workflow:
  1. Probe: Check engine is executable
  2. Start: Launch engine process
  3. Ready: Verify API endpoint is ready
  4. Smoke: Run real generation test
  5. Perf: Measure performance metrics
  6. Receipt: Generate signed capability receipt

The receipt can then be used by RouteInfra's Evidence Router for intelligent
cross-engine routing based on verified capabilities, not just claims.
        """,
    )

    parser.add_argument(
        "--engine",
        required=True,
        choices=["vllm", "sglang"],
        help="Engine to test (vllm, sglang)",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Model ID (e.g., Qwen/Qwen2.5-1.5B-Instruct)",
    )
    parser.add_argument(
        "--device",
        required=True,
        help="Device (e.g., cuda:0, cpu)",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output path for receipt JSON file",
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
        help="Timeout in seconds for readiness check (default: 120)",
    )
    parser.add_argument(
        "--smoke-prompt",
        default="Hello, world!",
        help="Prompt for smoke test (default: 'Hello, world!')",
    )
    parser.add_argument(
        "--smoke-max-tokens",
        type=int,
        default=10,
        help="Max tokens for smoke test (default: 10)",
    )
    parser.add_argument(
        "--log-level",
        default="info",
        choices=["debug", "info", "warning", "error", "critical"],
        help="Logging level (default: info)",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="Show version and exit",
    )

    args = parser.parse_args()

    # Setup logging
    log_level = parse_log_level(args.log_level)
    logger = setup_logger(
        "routeinfra.generate_receipt",
        level=log_level,
        log_to_file=False,
        log_to_console=True,
    )

    logger.info(f"Starting receipt generation for {args.engine}")
    logger.debug(f"Configuration: model={args.model}, device={args.device}, port={args.port}")

    # 创建输出目录
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 构建配置
    config = ReceiptGenerationConfig(
        engine=args.engine,
        model_id=args.model,
        device=args.device,
        port=args.port,
        timeout_s=args.timeout,
        smoke_test_prompt=args.smoke_prompt,
        smoke_test_max_tokens=args.smoke_max_tokens,
    )

    print(f"🔍 Generating capability receipt for {args.engine}...")
    print(f"   Model: {args.model}")
    print(f"   Device: {args.device}")
    print(f"   Port: {args.port}")
    print()

    try:
        # 生成 receipt
        logger.info("Generating capability receipt...")
        receipt = generate_capability_receipt(config)

        # 保存到文件
        save_receipt_to_file(receipt, str(output_path))
        logger.info(f"Receipt saved to {output_path}")

        # 输出结果
        if receipt.status == ReceiptStatus.VERIFIED:
            print("✅ Receipt generation succeeded!")
            print(f"   Status: VERIFIED")
            print(f"   Evidence hash: {receipt.evidence_hash[:16]}...")
            print(f"   Saved to: {output_path}")

            # 显示性能指标
            if receipt.evidence and "performance" in receipt.evidence:
                perf = receipt.evidence["performance"]
                if perf.get("throughput_tokens_per_s"):
                    print(f"   Throughput: {perf['throughput_tokens_per_s']:.1f} tokens/s")
                    logger.info(f"Performance: {perf['throughput_tokens_per_s']:.1f} tokens/s")

            print()
            print("This receipt can now be used by RouteInfra's Evidence Router")
            print("for cross-engine routing based on verified capabilities.")
            logger.info("Receipt generation completed successfully")
            return 0

        else:
            print("❌ Receipt generation failed")
            print(f"   Status: {receipt.status.value}")
            if receipt.failure_reason:
                print(f"   Reason: {receipt.failure_reason}")
                logger.error(f"Receipt generation failed: {receipt.failure_reason}")
            print(f"   Saved to: {output_path}")
            return 1

    except Exception as e:
        print(f"❌ Error: {e}")
        logger.error(f"Receipt generation error: {e}", exc_info=True)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
