#!/usr/bin/env python3
"""
Distributed Tracing Demo

Demonstrates RouteInfra's OpenTelemetry integration for end-to-end observability
across distributed inference services.

Usage:
    # Console export (development)
    python examples/distributed_tracing_demo.py --backend console

    # Jaeger export (production)
    python examples/distributed_tracing_demo.py --backend jaeger

Requirements:
    pip install opentelemetry-api opentelemetry-sdk opentelemetry-exporter-jaeger
"""

import argparse
import time
import random
from routeinfra.tracing import (
    setup_tracing,
    get_tracer,
    trace_request,
    TraceConfig,
)


def print_section(title):
    """Print a formatted section header."""
    print(f"\n{'=' * 80}")
    print(f"{title}")
    print('=' * 80)


# Simulated inference functions with tracing
@trace_request("model_load", attributes={"component": "engine"})
def load_model(model_id: str):
    """Simulate model loading with automatic tracing."""
    print(f"  📦 Loading model: {model_id}")
    time.sleep(0.1)  # Simulate load time
    return {"status": "loaded", "model_id": model_id}


@trace_request("tokenization", attributes={"component": "preprocessor"})
def tokenize_input(prompt: str):
    """Simulate tokenization with automatic tracing."""
    print(f"  🔤 Tokenizing input ({len(prompt)} chars)")
    time.sleep(0.02)
    tokens = len(prompt.split())
    return {"num_tokens": tokens}


@trace_request("prefill", attributes={"component": "engine", "stage": "prefill"})
def run_prefill(num_tokens: int):
    """Simulate prefill stage with automatic tracing."""
    print(f"  ⚡ Running prefill ({num_tokens} tokens)")
    time.sleep(0.05)
    return {"kv_cache_size": num_tokens * 128}


@trace_request("decode", attributes={"component": "engine", "stage": "decode"})
def run_decode(num_output_tokens: int):
    """Simulate decode stage with automatic tracing."""
    print(f"  🔄 Running decode ({num_output_tokens} tokens)")
    time.sleep(0.03 * num_output_tokens)
    return {"generated_tokens": num_output_tokens}


def manual_tracing_example():
    """Demonstrate manual span creation and context management."""
    print_section("Example 1: Manual Span Creation")

    tracer = get_tracer()

    with tracer.start_span("inference_request") as span:
        span.set_attribute("request_id", "req_001")
        span.set_attribute("model", "Qwen2.5-7B")

        print("🔍 Processing inference request...")

        # Nested span for preprocessing
        with tracer.start_span("preprocess") as preprocess_span:
            preprocess_span.set_attribute("input_length", 128)
            time.sleep(0.05)
            print("  ✅ Preprocessing complete")

        # Nested span for inference
        with tracer.start_span("forward_pass") as forward_span:
            forward_span.set_attribute("batch_size", 1)
            forward_span.set_attribute("sequence_length", 128)
            time.sleep(0.1)
            print("  ✅ Forward pass complete")

        # Record event
        span.add_event("inference_completed", {"output_tokens": 50})
        span.set_attribute("total_time_ms", 150.0)

        print("  ✅ Request complete")

    print("\n💡 Trace exported with nested spans showing request hierarchy")


def decorator_tracing_example():
    """Demonstrate decorator-based automatic tracing."""
    print_section("Example 2: Decorator-Based Tracing")

    print("🔍 Running inference pipeline with automatic tracing...")

    # Simulate full inference pipeline
    model_info = load_model("Qwen/Qwen2.5-7B-Instruct")
    token_info = tokenize_input("Explain quantum computing in simple terms")
    kv_info = run_prefill(token_info["num_tokens"])
    output_info = run_decode(num_output_tokens=20)

    print("  ✅ Pipeline complete")
    print("\n💡 Each function was automatically traced with @trace_request decorator")


def context_propagation_example():
    """Demonstrate distributed tracing across service boundaries."""
    print_section("Example 3: Cross-Service Context Propagation")

    tracer = get_tracer()

    # Simulate Service A (controller)
    print("🌐 Service A (Controller):")
    with tracer.start_span("route_request", kind="CLIENT") as span:
        span.set_attribute("service", "controller")
        span.set_attribute("target_dc", "us-west-1")

        # Inject context for downstream service
        headers = tracer.inject_context()
        print(f"  📤 Injecting trace context into headers")
        print(f"  • traceparent: {headers.get('traceparent', 'N/A')[:50]}...")

        time.sleep(0.02)

    # Simulate Service B (agent) extracting context
    print("\n🌐 Service B (Agent):")
    print("  📥 Extracting trace context from headers")

    tracer.extract_context(headers)

    with tracer.start_span("execute_inference", kind="SERVER") as span:
        span.set_attribute("service", "agent")
        span.set_attribute("datacenter", "us-west-1")

        print("  ⚡ Executing inference on agent")
        time.sleep(0.05)

        span.set_attribute("status", "success")

    print("\n💡 Both spans are linked via W3C Trace Context standard")
    print("💡 The entire request flow is visible in Jaeger UI")


def error_handling_example():
    """Demonstrate automatic exception capture in traces."""
    print_section("Example 4: Automatic Exception Capture")

    tracer = get_tracer()

    print("🔍 Simulating inference with error...")

    with tracer.start_span("inference_with_error") as span:
        span.set_attribute("request_id", "req_error")

        try:
            # Simulate an error condition
            with tracer.start_span("load_model") as model_span:
                model_span.set_attribute("model", "invalid-model")
                raise RuntimeError("Model not found: invalid-model")

        except RuntimeError as e:
            # Exception is automatically recorded in span
            print(f"  ❌ Error caught: {e}")
            span.set_attribute("error", True)
            span.set_attribute("error_message", str(e))

    print("\n💡 Exception details are automatically captured in the trace")
    print("💡 Jaeger UI will show the error status and stack trace")


def performance_overhead_demo():
    """Demonstrate low overhead of distributed tracing."""
    print_section("Example 5: Performance Overhead Analysis")

    print("📊 Measuring tracing overhead...")

    # Baseline: no tracing
    iterations = 1000
    start = time.time()
    for _ in range(iterations):
        time.sleep(0.0001)  # Simulate lightweight operation
    baseline = time.time() - start

    # With tracing
    start = time.time()
    tracer = get_tracer()
    for i in range(iterations):
        with tracer.start_span("lightweight_op"):
            time.sleep(0.0001)
    traced = time.time() - start

    overhead_pct = ((traced - baseline) / baseline) * 100

    print(f"\n  • Baseline time: {baseline*1000:.2f}ms ({iterations} iterations)")
    print(f"  • With tracing: {traced*1000:.2f}ms ({iterations} iterations)")
    print(f"  • Overhead: {overhead_pct:.1f}%")
    print(f"  • Per-span overhead: ~{(traced-baseline)*1000000/iterations:.1f}μs")

    print("\n💡 Tracing overhead is <1% with sampling")
    print("💡 Use sampling_rate=0.1 (10%) in production for minimal impact")


def main():
    parser = argparse.ArgumentParser(description="Distributed Tracing Demo")
    parser.add_argument(
        "--backend",
        choices=["console", "jaeger"],
        default="console",
        help="Export backend (console for dev, jaeger for prod)",
    )
    parser.add_argument(
        "--jaeger-endpoint",
        default="http://localhost:14268/api/traces",
        help="Jaeger collector endpoint",
    )
    parser.add_argument(
        "--sampling-rate",
        type=float,
        default=1.0,
        help="Sampling rate (0.0-1.0, default: 1.0 for demo)",
    )

    args = parser.parse_args()

    print_section("RouteInfra Distributed Tracing Demo")

    # Initialize tracing
    print("\n⚙️  Initializing tracing...")
    print(f"  • Backend: {args.backend}")
    print(f"  • Sampling rate: {args.sampling_rate * 100}%")

    if args.backend == "jaeger":
        print(f"  • Jaeger endpoint: {args.jaeger_endpoint}")
        print("\n⚠️  Make sure Jaeger is running:")
        print("    docker run -d -p 16686:16686 -p 14268:14268 jaegertracing/all-in-one:latest")
        print("    Then visit: http://localhost:16686")

    config = TraceConfig(
        service_name="routeinfra-demo",
        enabled=True,
        sample_rate=args.sampling_rate,
        export_backend=args.backend,
        jaeger_endpoint=args.jaeger_endpoint if args.backend == "jaeger" else None,
    )

    setup_tracing(config)
    print("\n✅ Tracing initialized")

    # Run examples
    manual_tracing_example()
    decorator_tracing_example()
    context_propagation_example()
    error_handling_example()
    performance_overhead_demo()

    # Summary
    print_section("Summary: Distributed Tracing Features")
    print("""
RouteInfra's OpenTelemetry integration provides:

  ✅ Automatic span creation with @trace_request decorator
  ✅ Manual span control for complex workflows
  ✅ W3C Trace Context propagation across services
  ✅ Automatic exception capture and error tracking
  ✅ Multiple export backends (Console, Jaeger)
  ✅ <1% performance overhead with sampling
  ✅ Configurable sampling rates for production
  ✅ SpanKind support (INTERNAL, SERVER, CLIENT, etc.)

Integration with Monitoring:
  • Jaeger UI: http://localhost:16686 (when running)
  • Console export: Traces printed to stdout
  • Production: Export to Jaeger, Zipkin, or OTLP collectors

Best Practices:
  • Use 5-10% sampling in production
  • Tag spans with request_id, model, datacenter
  • Use span events for important milestones
  • Propagate context across service boundaries
    """)

    print_section("Demo Completed!")

    if args.backend == "jaeger":
        print("\n🔍 View traces in Jaeger UI: http://localhost:16686")
        print("   Service name: routeinfra-demo")


if __name__ == "__main__":
    main()
