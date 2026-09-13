# SPDX-License-Identifier: Apache-2.0
"""
Distributed tracing implementation using OpenTelemetry.

Provides tracer infrastructure with:
- Automatic OpenTelemetry initialization
- Graceful degradation when OpenTelemetry not installed
- Context propagation for distributed traces
- Multiple export backends (console, Jaeger)
- Decorator API for easy instrumentation

References:
- OpenTelemetry Python: https://opentelemetry.io/docs/languages/python/
- W3C Trace Context: https://www.w3.org/TR/trace-context/
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Callable
from contextlib import contextmanager
import functools

# Try to import OpenTelemetry, gracefully degrade if not available
try:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import (
        BatchSpanProcessor,
        ConsoleSpanExporter,
    )
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.trace import Status, StatusCode, SpanKind
    from opentelemetry.trace.propagation.tracecontext import (
        TraceContextTextMapPropagator,
    )

    HAS_OTEL = True

    # Try to import Jaeger exporter (optional)
    try:
        from opentelemetry.exporter.jaeger.thrift import JaegerExporter
        HAS_JAEGER = True
    except ImportError:
        HAS_JAEGER = False

except ImportError:
    HAS_OTEL = False
    HAS_JAEGER = False

    # Provide no-op implementations
    class SpanKind:
        INTERNAL = "INTERNAL"
        SERVER = "SERVER"
        CLIENT = "CLIENT"
        PRODUCER = "PRODUCER"
        CONSUMER = "CONSUMER"


@dataclass
class TraceConfig:
    """Configuration for distributed tracing."""

    service_name: str = "routeinfra"
    """Name of the service for tracing."""

    enabled: bool = True
    """Whether tracing is enabled."""

    sample_rate: float = 1.0
    """Sampling rate (0.0-1.0). 1.0 = trace everything."""

    jaeger_endpoint: Optional[str] = None
    """Jaeger collector endpoint (e.g., http://localhost:14268/api/traces)."""

    console_export: bool = False
    """Whether to export traces to console (for development)."""

    propagate_context: bool = True
    """Whether to propagate trace context across service boundaries."""


class RouteInfraTracer:
    """
    Tracer for RouteInfra distributed tracing.

    Provides span management, context propagation, and export capabilities.
    Gracefully degrades to no-op when OpenTelemetry is not installed.
    """

    def __init__(self, config: TraceConfig):
        """
        Initialize tracer.

        Args:
            config: Tracing configuration
        """
        self.config = config
        self.enabled = config.enabled and HAS_OTEL

        if self.enabled:
            self._setup_tracing()
        else:
            self.tracer = None
            self.propagator = None

    def _setup_tracing(self):
        """Set up OpenTelemetry tracing infrastructure."""
        # Create resource with service name
        resource = Resource.create({"service.name": self.config.service_name})

        # Create tracer provider
        provider = TracerProvider(resource=resource)

        # Add console exporter if requested
        if self.config.console_export:
            console_exporter = ConsoleSpanExporter()
            provider.add_span_processor(BatchSpanProcessor(console_exporter))

        # Add Jaeger exporter if configured and available
        if self.config.jaeger_endpoint and HAS_JAEGER:
            jaeger_exporter = JaegerExporter(
                collector_endpoint=self.config.jaeger_endpoint,
            )
            provider.add_span_processor(BatchSpanProcessor(jaeger_exporter))

        # Set as global tracer provider
        trace.set_tracer_provider(provider)

        # Get tracer instance
        self.tracer = trace.get_tracer(__name__)

        # Set up context propagator
        if self.config.propagate_context:
            self.propagator = TraceContextTextMapPropagator()
        else:
            self.propagator = None

    @contextmanager
    def start_span(
        self,
        name: str,
        kind: str = "INTERNAL",
        attributes: Optional[Dict[str, Any]] = None,
        context: Optional[Any] = None,
    ):
        """
        Start a new span as a context manager.

        Args:
            name: Span name
            kind: Span kind string (INTERNAL, SERVER, CLIENT, PRODUCER, CONSUMER)
            attributes: Optional attributes to set on the span
            context: Optional parent context for distributed tracing

        Yields:
            Span object (or None if tracing disabled)

        Example:
            with tracer.start_span("prefill", attributes={"batch_size": 4}):
                result = run_prefill()
        """
        if not self.enabled or self.tracer is None:
            # No-op span
            yield None
            return

        # Map string kind to SpanKind enum
        span_kind = getattr(SpanKind, kind.upper(), SpanKind.INTERNAL)

        # Use start_as_current_span which returns context manager
        with self.tracer.start_as_current_span(name, kind=span_kind) as span:
            try:
                # Set attributes if provided
                if attributes:
                    for key, value in attributes.items():
                        span.set_attribute(key, value)

                yield span

                # Mark span as OK if no exception
                if HAS_OTEL:
                    span.set_status(Status(StatusCode.OK))

            except Exception as e:
                # Record exception and mark span as error
                if HAS_OTEL and span:
                    span.record_exception(e)
                    span.set_status(Status(StatusCode.ERROR, str(e)))
                raise

    def inject_context(self, headers: Dict[str, str]) -> None:
        """
        Inject trace context into headers for outgoing requests.

        Args:
            headers: Dictionary to inject context into (modified in place)

        Example:
            headers = {}
            tracer.inject_context(headers)
            response = requests.post(url, headers=headers)
        """
        if not self.enabled or not self.propagator:
            return

        self.propagator.inject(headers)

    def extract_context(self, headers: Dict[str, str]) -> Optional[Any]:
        """
        Extract trace context from incoming request headers.

        Args:
            headers: Dictionary containing trace context headers

        Returns:
            Extracted context object (or None if no context found)

        Example:
            context = tracer.extract_context(request.headers)
            with tracer.start_span("handle_request", context=context):
                process_request()
        """
        if not self.enabled or not self.propagator:
            return None

        return self.propagator.extract(headers)

    def add_event(self, name: str, attributes: Optional[Dict[str, Any]] = None):
        """
        Add an event to the current span.

        Args:
            name: Event name
            attributes: Optional event attributes
        """
        if not self.enabled:
            return

        current_span = trace.get_current_span()
        if current_span:
            current_span.add_event(name, attributes=attributes or {})

    def set_attribute(self, key: str, value: Any):
        """
        Set an attribute on the current span.

        Args:
            key: Attribute key
            value: Attribute value
        """
        if not self.enabled:
            return

        current_span = trace.get_current_span()
        if current_span:
            current_span.set_attribute(key, value)

    def shutdown(self):
        """Shutdown tracing and flush pending spans."""
        if self.enabled and HAS_OTEL:
            trace.get_tracer_provider().shutdown()


# Global tracer instance
_global_tracer: Optional[RouteInfraTracer] = None


def setup_tracing(config: TraceConfig) -> RouteInfraTracer:
    """
    Set up global tracing infrastructure.

    Should be called once at application startup.

    Args:
        config: Tracing configuration

    Returns:
        Initialized tracer instance

    Example:
        from routeinfra.tracing import setup_tracing, TraceConfig

        config = TraceConfig(
            service_name="routeinfra-controller",
            enabled=True,
            sample_rate=1.0,
        )
        tracer = setup_tracing(config)
    """
    global _global_tracer
    _global_tracer = RouteInfraTracer(config)
    return _global_tracer


def get_tracer() -> RouteInfraTracer:
    """
    Get the global tracer instance.

    If no tracer has been set up, creates a default one.

    Returns:
        Global tracer instance
    """
    global _global_tracer

    if _global_tracer is None:
        # Create default tracer
        config = TraceConfig(enabled=False)  # Disabled by default
        _global_tracer = RouteInfraTracer(config)

    return _global_tracer


def trace_request(
    span_name: str,
    kind: str = "INTERNAL",
    attributes: Optional[Dict[str, Any]] = None,
):
    """
    Decorator for automatic span creation around a function.

    Args:
        span_name: Name of the span
        kind: Span kind string (INTERNAL, SERVER, CLIENT, etc.)
        attributes: Optional attributes to set on the span

    Example:
        @trace_request("inference_request", attributes={"model": "qwen"})
        def handle_inference(request):
            return model.generate(request)
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            tracer = get_tracer()
            with tracer.start_span(span_name, kind=kind, attributes=attributes):
                return func(*args, **kwargs)
        return wrapper
    return decorator
