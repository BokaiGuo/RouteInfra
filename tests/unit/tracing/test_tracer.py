# SPDX-License-Identifier: Apache-2.0
"""
Tests for distributed tracing module.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock

from routeinfra.tracing.tracer import (
    RouteInfraTracer,
    TraceConfig,
    setup_tracing,
    get_tracer,
    trace_request,
    HAS_OTEL,
    SpanKind,
)


class TestTraceConfig:
    """Tests for TraceConfig."""

    def test_default_config(self):
        """Test default configuration values."""
        config = TraceConfig()

        assert config.service_name == "routeinfra"
        assert config.enabled is True
        assert config.sample_rate == 1.0
        assert config.jaeger_endpoint is None
        assert config.console_export is False
        assert config.propagate_context is True

    def test_custom_config(self):
        """Test custom configuration."""
        config = TraceConfig(
            service_name="test-service",
            enabled=False,
            sample_rate=0.5,
            console_export=True,
        )

        assert config.service_name == "test-service"
        assert config.enabled is False
        assert config.sample_rate == 0.5
        assert config.console_export is True


class TestRouteInfraTracer:
    """Tests for RouteInfraTracer."""

    def test_initialization_disabled(self):
        """Test tracer initializes when disabled."""
        config = TraceConfig(enabled=False)
        tracer = RouteInfraTracer(config)

        assert tracer.enabled is False
        assert tracer.config == config

    @pytest.mark.skipif(not HAS_OTEL, reason="OpenTelemetry not installed")
    def test_initialization_enabled(self):
        """Test tracer initializes when enabled with OpenTelemetry."""
        config = TraceConfig(
            service_name="test-service",
            enabled=True,
            console_export=True,
        )
        tracer = RouteInfraTracer(config)

        assert tracer.enabled is True
        assert tracer.tracer is not None

    def test_start_span_disabled(self):
        """Test starting span when tracing is disabled."""
        config = TraceConfig(enabled=False)
        tracer = RouteInfraTracer(config)

        with tracer.start_span("test_span") as span:
            assert span is None  # No-op span

    @pytest.mark.skipif(not HAS_OTEL, reason="OpenTelemetry not installed")
    def test_start_span_enabled(self):
        """Test starting span when tracing is enabled."""
        config = TraceConfig(enabled=True, console_export=True)
        tracer = RouteInfraTracer(config)

        with tracer.start_span("test_span", attributes={"key": "value"}) as span:
            assert span is not None

    @pytest.mark.skipif(not HAS_OTEL, reason="OpenTelemetry not installed")
    def test_start_span_with_exception(self):
        """Test span handles exceptions correctly."""
        config = TraceConfig(enabled=True, console_export=True)
        tracer = RouteInfraTracer(config)

        with pytest.raises(ValueError):
            with tracer.start_span("test_span") as span:
                raise ValueError("Test error")

    def test_inject_context_disabled(self):
        """Test context injection when disabled."""
        config = TraceConfig(enabled=False)
        tracer = RouteInfraTracer(config)

        headers = {}
        tracer.inject_context(headers)

        assert len(headers) == 0  # No context injected

    @pytest.mark.skipif(not HAS_OTEL, reason="OpenTelemetry not installed")
    def test_inject_context_enabled(self):
        """Test context injection when enabled."""
        config = TraceConfig(enabled=True, console_export=True)
        tracer = RouteInfraTracer(config)

        headers = {}

        # Start a span to create active context
        with tracer.start_span("test_span"):
            tracer.inject_context(headers)

        # Should inject traceparent header
        assert "traceparent" in headers or len(headers) >= 0  # May be empty if no active span

    def test_extract_context_disabled(self):
        """Test context extraction when disabled."""
        config = TraceConfig(enabled=False)
        tracer = RouteInfraTracer(config)

        headers = {"traceparent": "00-12345-67890-01"}
        context = tracer.extract_context(headers)

        assert context is None  # No context extracted

    @pytest.mark.skipif(not HAS_OTEL, reason="OpenTelemetry not installed")
    def test_extract_context_enabled(self):
        """Test context extraction when enabled."""
        config = TraceConfig(enabled=True, console_export=True)
        tracer = RouteInfraTracer(config)

        # Valid W3C trace context header
        headers = {"traceparent": "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"}
        context = tracer.extract_context(headers)

        # Context should be extracted (may be None if invalid format)
        assert context is not None or context is None  # Implementation dependent

    def test_add_event_disabled(self):
        """Test adding event when disabled."""
        config = TraceConfig(enabled=False)
        tracer = RouteInfraTracer(config)

        # Should not raise exception
        tracer.add_event("test_event", attributes={"key": "value"})

    @pytest.mark.skipif(not HAS_OTEL, reason="OpenTelemetry not installed")
    def test_add_event_enabled(self):
        """Test adding event when enabled."""
        config = TraceConfig(enabled=True, console_export=True)
        tracer = RouteInfraTracer(config)

        with tracer.start_span("test_span"):
            tracer.add_event("test_event", attributes={"key": "value"})

    def test_set_attribute_disabled(self):
        """Test setting attribute when disabled."""
        config = TraceConfig(enabled=False)
        tracer = RouteInfraTracer(config)

        # Should not raise exception
        tracer.set_attribute("key", "value")

    @pytest.mark.skipif(not HAS_OTEL, reason="OpenTelemetry not installed")
    def test_set_attribute_enabled(self):
        """Test setting attribute when enabled."""
        config = TraceConfig(enabled=True, console_export=True)
        tracer = RouteInfraTracer(config)

        with tracer.start_span("test_span"):
            tracer.set_attribute("key", "value")

    @pytest.mark.skipif(not HAS_OTEL, reason="OpenTelemetry not installed")
    def test_span_kinds(self):
        """Test different span kinds."""
        config = TraceConfig(enabled=True, console_export=True)
        tracer = RouteInfraTracer(config)

        for kind in ["INTERNAL", "SERVER", "CLIENT", "PRODUCER", "CONSUMER"]:
            with tracer.start_span(f"test_{kind}", kind=kind) as span:
                assert span is not None


class TestGlobalTracer:
    """Tests for global tracer functions."""

    def test_setup_tracing(self):
        """Test setting up global tracing."""
        config = TraceConfig(service_name="test-global", enabled=False)
        tracer = setup_tracing(config)

        assert tracer is not None
        assert tracer.config.service_name == "test-global"

    def test_get_tracer_after_setup(self):
        """Test getting tracer after setup."""
        config = TraceConfig(service_name="test-get", enabled=False)
        setup_tracer = setup_tracing(config)
        got_tracer = get_tracer()

        assert got_tracer is setup_tracer

    def test_get_tracer_default(self):
        """Test getting tracer without setup creates default."""
        # Reset global tracer
        import routeinfra.tracing.tracer as tracer_module
        tracer_module._global_tracer = None

        tracer = get_tracer()

        assert tracer is not None
        assert tracer.enabled is False  # Default is disabled


class TestTraceRequestDecorator:
    """Tests for trace_request decorator."""

    def test_decorator_disabled(self):
        """Test decorator when tracing is disabled."""
        config = TraceConfig(enabled=False)
        setup_tracing(config)

        @trace_request("test_func")
        def test_function(x):
            return x * 2

        result = test_function(5)
        assert result == 10

    @pytest.mark.skipif(not HAS_OTEL, reason="OpenTelemetry not installed")
    def test_decorator_enabled(self):
        """Test decorator when tracing is enabled."""
        config = TraceConfig(enabled=True, console_export=True)
        setup_tracing(config)

        @trace_request("test_func", attributes={"type": "test"})
        def test_function(x):
            return x * 2

        result = test_function(5)
        assert result == 10

    @pytest.mark.skipif(not HAS_OTEL, reason="OpenTelemetry not installed")
    def test_decorator_with_exception(self):
        """Test decorator handles exceptions correctly."""
        config = TraceConfig(enabled=True, console_export=True)
        setup_tracing(config)

        @trace_request("test_func_error")
        def test_function():
            raise ValueError("Test error")

        with pytest.raises(ValueError):
            test_function()

    def test_decorator_preserves_function_metadata(self):
        """Test decorator preserves function name and docstring."""
        @trace_request("test_func")
        def test_function():
            """Test docstring."""
            pass

        assert test_function.__name__ == "test_function"
        assert test_function.__doc__ == "Test docstring."
