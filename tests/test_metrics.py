# SPDX-License-Identifier: Apache-2.0
"""Tests for Prometheus metrics collection."""

import pytest

from routeinfra.metrics import MetricsCollector, ControllerMetrics, AgentMetrics


class TestControllerMetrics:
    def test_initial_state(self):
        metrics = ControllerMetrics()
        assert metrics.route_requests_total == 0
        assert metrics.route_requests_success == 0
        assert metrics.route_requests_failed == 0
        assert metrics.active_nodes == 0
        assert metrics.routing_candidates == 0
        assert metrics.route_latency_avg() == 0.0

    def test_route_latency_calculation(self):
        metrics = ControllerMetrics(
            route_latency_sum=10.0,
            route_latency_count=5,
        )
        assert metrics.route_latency_avg() == 2.0


class TestAgentMetrics:
    def test_initial_state(self):
        metrics = AgentMetrics()
        assert metrics.executions_total == 0
        assert metrics.executions_success == 0
        assert metrics.executions_failed == 0
        assert metrics.tokens_generated == 0
        assert metrics.execution_latency_avg() == 0.0
        assert metrics.tokens_per_second() == 0.0

    def test_execution_latency_calculation(self):
        metrics = AgentMetrics(
            execution_latency_sum=5.0,
            execution_latency_count=2,
        )
        assert metrics.execution_latency_avg() == 2.5

    def test_tokens_per_second_calculation(self):
        metrics = AgentMetrics(
            tokens_generated=1000,
            execution_latency_sum=2.0,
        )
        assert metrics.tokens_per_second() == 500.0


class TestMetricsCollector:
    def test_record_route_request_success(self):
        collector = MetricsCollector()
        collector.record_route_request(success=True, latency_seconds=0.5)

        metrics = collector.get_controller_metrics()
        assert metrics.route_requests_total == 1
        assert metrics.route_requests_success == 1
        assert metrics.route_requests_failed == 0
        assert metrics.route_latency_sum == 0.5
        assert metrics.route_latency_count == 1

    def test_record_route_request_failure(self):
        collector = MetricsCollector()
        collector.record_route_request(success=False, latency_seconds=0.3)

        metrics = collector.get_controller_metrics()
        assert metrics.route_requests_total == 1
        assert metrics.route_requests_success == 0
        assert metrics.route_requests_failed == 1
        assert metrics.route_latency_sum == 0.3

    def test_record_heartbeat(self):
        collector = MetricsCollector()
        collector.record_heartbeat()
        collector.record_heartbeat()

        metrics = collector.get_controller_metrics()
        assert metrics.heartbeats_total == 2

    def test_update_node_count(self):
        collector = MetricsCollector()
        collector.update_node_count(active_nodes=5, routing_candidates=12)

        metrics = collector.get_controller_metrics()
        assert metrics.active_nodes == 5
        assert metrics.routing_candidates == 12

    def test_record_execution_success(self):
        collector = MetricsCollector()
        collector.record_execution(success=True, latency_seconds=1.2, tokens=50)

        metrics = collector.get_agent_metrics()
        assert metrics.executions_total == 1
        assert metrics.executions_success == 1
        assert metrics.executions_failed == 0
        assert metrics.execution_latency_sum == 1.2
        assert metrics.tokens_generated == 50

    def test_record_execution_failure(self):
        collector = MetricsCollector()
        collector.record_execution(success=False, latency_seconds=0.8, tokens=0)

        metrics = collector.get_agent_metrics()
        assert metrics.executions_total == 1
        assert metrics.executions_success == 0
        assert metrics.executions_failed == 1

    def test_record_model_lifecycle(self):
        collector = MetricsCollector()
        collector.record_model_load()
        collector.record_model_load()
        collector.record_model_unload()

        metrics = collector.get_agent_metrics()
        assert metrics.model_loads == 2
        assert metrics.model_unloads == 1

    def test_prometheus_export_format(self):
        collector = MetricsCollector()
        collector.record_route_request(success=True, latency_seconds=0.5)
        collector.record_execution(success=True, latency_seconds=1.0, tokens=100)

        output = collector.export_prometheus()

        # Check for key metric lines
        assert "routeinfra_route_requests_total 1" in output
        assert "routeinfra_route_requests_success 1" in output
        assert "routeinfra_executions_total 1" in output
        assert "routeinfra_tokens_generated_total 100" in output
        assert "# HELP" in output
        assert "# TYPE" in output

    def test_thread_safety_concurrent_updates(self):
        """Test that metrics remain consistent under concurrent updates."""
        import threading

        collector = MetricsCollector()
        iterations = 100

        def record_routes():
            for _ in range(iterations):
                collector.record_route_request(success=True, latency_seconds=0.01)

        def record_executions():
            for _ in range(iterations):
                collector.record_execution(success=True, latency_seconds=0.01, tokens=10)

        threads = [
            threading.Thread(target=record_routes),
            threading.Thread(target=record_routes),
            threading.Thread(target=record_executions),
            threading.Thread(target=record_executions),
        ]

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        controller_metrics = collector.get_controller_metrics()
        agent_metrics = collector.get_agent_metrics()

        assert controller_metrics.route_requests_total == iterations * 2
        assert agent_metrics.executions_total == iterations * 2
        assert agent_metrics.tokens_generated == iterations * 2 * 10
