# SPDX-License-Identifier: Apache-2.0
"""
Distributed tracing infrastructure using OpenTelemetry.

This module provides RouteInfra's distributed tracing capabilities:
- Automatic span creation and lifecycle management
- Context propagation across service boundaries
- Configurable export backends (console, Jaeger)
- Graceful degradation when OpenTelemetry is not installed

Example usage:
    from routeinfra.tracing import setup_tracing, TraceConfig, get_tracer

    # Initialize tracing at application startup
    config = TraceConfig(
        service_name="routeinfra-controller",
        enabled=True,
        sample_rate=1.0,
    )
    tracer = setup_tracing(config)

    # Use context manager for manual instrumentation
    with tracer.start_span("prefill", attributes={"batch_size": 4}):
        result = run_prefill()

    # Or use decorator for automatic instrumentation
    from routeinfra.tracing import trace_request

    @trace_request("inference_request")
    def handle_inference(request):
        return model.generate(request)
"""

from routeinfra.tracing.tracer import (
    RouteInfraTracer,
    TraceConfig,
    setup_tracing,
    get_tracer,
    trace_request,
)

__all__ = [
    "RouteInfraTracer",
    "TraceConfig",
    "setup_tracing",
    "get_tracer",
    "trace_request",
]
