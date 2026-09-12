#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Generate capability receipt matrix for multiple engines/models/devices.

This script automates the generation of capability receipts across a matrix
of configurations, enabling comprehensive capability verification for RouteInfra's
evidence-driven routing.

Example usage:
    # Generate receipts for all configurations
    python scripts/generate_receipt_matrix.py --output receipts/

    # Generate receipts for specific engine
    python scripts/generate_receipt_matrix.py --engine vllm --output receipts/

    # Generate receipts for specific model
    python scripts/generate_receipt_matrix.py --model Qwen/Qwen2.5-1.5B-Instruct --output receipts/
"""

import argparse
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Dict, Any

from routeinfra.tools.generate_receipt import (
    ReceiptGenerationConfig,
    generate_capability_receipt,
    save_receipt_to_file,
)
from routeinfra.contracts import CapabilityState
from routeinfra.core.logging import setup_logger, parse_log_level


# Default test matrix
DEFAULT_ENGINES = ["vllm", "sglang"]
DEFAULT_MODELS = [
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
]
DEFAULT_DEVICES = ["cuda:0", "cpu"]
DEFAULT_PORT_START = 8000


def generate_matrix(
    engines: List[str],
    models: List[str],
    devices: List[str],
    port_start: int = DEFAULT_PORT_START,
) -> List[ReceiptGenerationConfig]:
    """Generate configuration matrix for receipt generation.

    Args:
        engines: List of engine names (vllm, sglang)
        models: List of model IDs
        devices: List of device identifiers (cuda:0, cpu, etc.)
        port_start: Starting port number (each config gets unique port)

    Returns:
        List of ReceiptGenerationConfig objects
    """
    configs = []
    port = port_start

    for engine in engines:
        for model in models:
            for device in devices:
                config = ReceiptGenerationConfig(
                    engine=engine,
                    model_id=model,
                    device=device,
                    port=port,
                    timeout_s=120,
                )
                configs.append(config)
                port += 1

    return configs


def generate_receipt_safe(
    config: ReceiptGenerationConfig,
    output_dir: Path,
    logger: logging.Logger,
) -> Dict[str, Any]:
    """Generate receipt with error handling and result reporting.

    Args:
        config: Receipt generation configuration
        output_dir: Output directory for receipt files
        logger: Logger instance

    Returns:
        Dictionary with generation result
    """
    # Generate filename
    model_name = config.model_id.replace("/", "_").replace(".", "_")
    device_name = config.device.replace(":", "_")
    filename = f"{config.engine}_{model_name}_{device_name}.json"
    output_path = output_dir / filename

    logger.info(f"Generating receipt: {config.engine}/{config.model_id}/{config.device}")

    try:
        receipt = generate_capability_receipt(config)
        save_receipt_to_file(receipt, str(output_path))

        result = {
            "config": {
                "engine": config.engine,
                "model_id": config.model_id,
                "device": config.device,
                "port": config.port,
            },
            "receipt_path": str(output_path),
            "state": receipt.state.value,
            "success": receipt.state == CapabilityState.VERIFIED,
        }

        if receipt.state == CapabilityState.VERIFIED:
            logger.info(f"✅ Receipt verified: {filename}")
            if receipt.metrics:
                throughput = receipt.metrics.get("throughput_tokens_per_s", 0.0)
                result["throughput_tokens_per_s"] = throughput
                logger.info(f"   Throughput: {throughput:.1f} tokens/s")
        else:
            logger.warning(f"❌ Receipt unavailable: {filename}")
            logger.warning(f"   Reason: {receipt.failure_detail}")
            result["failure_code"] = receipt.failure_code.value if receipt.failure_code else None
            result["failure_detail"] = receipt.failure_detail

        return result

    except Exception as e:
        logger.error(f"❌ Receipt generation error: {filename}")
        logger.error(f"   Error: {e}", exc_info=True)
        return {
            "config": {
                "engine": config.engine,
                "model_id": config.model_id,
                "device": config.device,
                "port": config.port,
            },
            "receipt_path": str(output_path),
            "success": False,
            "error": str(e),
        }


def print_summary(results: List[Dict[str, Any]], logger: logging.Logger) -> None:
    """Print summary of receipt generation results.

    Args:
        results: List of generation results
        logger: Logger instance
    """
    total = len(results)
    verified = sum(1 for r in results if r.get("success"))
    unavailable = sum(1 for r in results if not r.get("success") and "state" in r)
    errors = sum(1 for r in results if "error" in r)

    print("\n" + "=" * 80)
    print("Receipt Generation Summary")
    print("=" * 80)
    print(f"Total configurations: {total}")
    print(f"✅ Verified: {verified}")
    print(f"❌ Unavailable: {unavailable}")
    print(f"💥 Errors: {errors}")
    print()

    if verified > 0:
        print("Verified Receipts:")
        for result in results:
            if result.get("success"):
                config = result["config"]
                throughput = result.get("throughput_tokens_per_s", 0.0)
                print(f"  ✅ {config['engine']}/{config['model_id']}/{config['device']}")
                if throughput > 0:
                    print(f"     Throughput: {throughput:.1f} tokens/s")
        print()

    if unavailable > 0:
        print("Unavailable Configurations:")
        for result in results:
            if not result.get("success") and "state" in result:
                config = result["config"]
                failure = result.get("failure_detail", "Unknown")
                print(f"  ❌ {config['engine']}/{config['model_id']}/{config['device']}")
                print(f"     Reason: {failure}")
        print()

    if errors > 0:
        print("Errors:")
        for result in results:
            if "error" in result:
                config = result["config"]
                error = result["error"]
                print(f"  💥 {config['engine']}/{config['model_id']}/{config['device']}")
                print(f"     Error: {error}")
        print()

    print("=" * 80)
    logger.info(f"Receipt generation complete: {verified}/{total} verified")


def main():
    parser = argparse.ArgumentParser(
        description="Generate capability receipt matrix for multiple configurations",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate receipts for all default configurations
  %(prog)s --output receipts/

  # Generate receipts for specific engine
  %(prog)s --engine vllm --output receipts/

  # Generate receipts for specific model and device
  %(prog)s --model Qwen/Qwen2.5-1.5B-Instruct --device cuda:0 --output receipts/

  # Use custom engine/model/device lists
  %(prog)s --engines vllm sglang --models Qwen/Qwen2.5-1.5B-Instruct \\
           --devices cuda:0 cuda:1 --output receipts/

  # Run with parallelism
  %(prog)s --workers 4 --output receipts/
        """,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for receipt files",
    )
    parser.add_argument(
        "--engines",
        nargs="+",
        default=None,
        help=f"Engines to test (default: {DEFAULT_ENGINES})",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Model IDs to test",
    )
    parser.add_argument(
        "--devices",
        nargs="+",
        default=None,
        help=f"Devices to test (default: {DEFAULT_DEVICES})",
    )
    parser.add_argument(
        "--port-start",
        type=int,
        default=DEFAULT_PORT_START,
        help=f"Starting port number (default: {DEFAULT_PORT_START})",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel workers (default: 1, sequential)",
    )
    parser.add_argument(
        "--log-level",
        default="info",
        choices=["debug", "info", "warning", "error", "critical"],
        help="Logging level (default: info)",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        help="Output summary to JSON file",
    )

    args = parser.parse_args()

    # Setup logging
    log_level = parse_log_level(args.log_level)
    logger = setup_logger(
        "routeinfra.receipt_matrix",
        level=log_level,
        log_to_file=False,
        log_to_console=True,
    )

    # Create output directory
    args.output.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {args.output}")

    # Use defaults if not specified
    engines = args.engines or DEFAULT_ENGINES
    models = args.models or DEFAULT_MODELS
    devices = args.devices or DEFAULT_DEVICES

    logger.info(f"Engines: {engines}")
    logger.info(f"Models: {models}")
    logger.info(f"Devices: {devices}")
    logger.info(f"Workers: {args.workers}")

    # Generate configuration matrix
    configs = generate_matrix(engines, models, devices, args.port_start)
    logger.info(f"Generated {len(configs)} configurations")

    print(f"\nGenerating {len(configs)} capability receipts...")
    print(f"Output directory: {args.output}\n")

    # Generate receipts
    results = []
    if args.workers == 1:
        # Sequential execution
        for config in configs:
            result = generate_receipt_safe(config, args.output, logger)
            results.append(result)
    else:
        # Parallel execution
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(generate_receipt_safe, config, args.output, logger): config
                for config in configs
            }

            for future in as_completed(futures):
                result = future.result()
                results.append(result)

    # Print summary
    print_summary(results, logger)

    # Save summary JSON if requested
    if args.summary_json:
        summary = {
            "total": len(results),
            "verified": sum(1 for r in results if r.get("success")),
            "unavailable": sum(1 for r in results if not r.get("success") and "state" in r),
            "errors": sum(1 for r in results if "error" in r),
            "results": results,
        }
        with open(args.summary_json, "w") as f:
            json.dump(summary, f, indent=2)
        logger.info(f"Summary saved to {args.summary_json}")

    # Exit code based on verification success
    verified_count = sum(1 for r in results if r.get("success"))
    if verified_count == 0:
        logger.error("No receipts verified successfully")
        return 1
    elif verified_count < len(results):
        logger.warning(f"Only {verified_count}/{len(results)} receipts verified")
        return 0  # Partial success is OK
    else:
        logger.info("All receipts verified successfully")
        return 0


if __name__ == "__main__":
    sys.exit(main())
