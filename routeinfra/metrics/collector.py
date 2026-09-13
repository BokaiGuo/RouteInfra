# SPDX-License-Identifier: Apache-2.0
"""Metrics collection for monitoring RouteInfra services."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from threading import Lock
from typing import Optional


@dataclass
class ControllerMetrics:
    """Metrics for Controller service."""

    # Request counters
    route_requests_total: int = 0
    route_requests_success: int = 0
    route_requests_failed: int = 0

    # Node metrics
    active_nodes: int = 0
    routing_candidates: int = 0

    # Latency tracking (in seconds)
    route_latency_sum: float = 0.0
    route_latency_count: int = 0

    # Heartbeat metrics
    heartbeats_total: int = 0

    def route_latency_avg(self) -> float:
        """Calculate average route latency."""
        if self.route_latency_count == 0:
            return 0.0
        return self.route_latency_sum / self.route_latency_count


@dataclass
class AgentMetrics:
    """Metrics for Agent service."""

    # Execution counters
    executions_total: int = 0
    executions_success: int = 0
    executions_failed: int = 0

    # Latency tracking (in seconds)
    execution_latency_sum: float = 0.0
    execution_latency_count: int = 0

    # Token metrics
    tokens_generated: int = 0

    # Resource metrics
    model_loads: int = 0
    model_unloads: int = 0

    def execution_latency_avg(self) -> float:
        """Calculate average execution latency."""
        if self.execution_latency_count == 0:
            return 0.0
        return self.execution_latency_sum / self.execution_latency_count

    def tokens_per_second(self) -> float:
        """Calculate throughput in tokens per second."""
        if self.execution_latency_sum == 0.0:
            return 0.0
        return self.tokens_generated / self.execution_latency_sum


class MetricsCollector:
    """Thread-safe metrics collector with Prometheus export."""

    def __init__(self) -> None:
        self._controller_metrics = ControllerMetrics()
        self._agent_metrics = AgentMetrics()
        self._lock = Lock()

    # Controller metrics methods

    def record_route_request(self, success: bool, latency_seconds: float) -> None:
        """Record a route request."""
        with self._lock:
            self._controller_metrics.route_requests_total += 1
            if success:
                self._controller_metrics.route_requests_success += 1
            else:
                self._controller_metrics.route_requests_failed += 1
            self._controller_metrics.route_latency_sum += latency_seconds
            self._controller_metrics.route_latency_count += 1

    def record_heartbeat(self) -> None:
        """Record a heartbeat."""
        with self._lock:
            self._controller_metrics.heartbeats_total += 1

    def update_node_count(self, active_nodes: int, routing_candidates: int) -> None:
        """Update node and candidate counts."""
        with self._lock:
            self._controller_metrics.active_nodes = active_nodes
            self._controller_metrics.routing_candidates = routing_candidates

    def get_controller_metrics(self) -> ControllerMetrics:
        """Get a snapshot of controller metrics."""
        with self._lock:
            return ControllerMetrics(
                route_requests_total=self._controller_metrics.route_requests_total,
                route_requests_success=self._controller_metrics.route_requests_success,
                route_requests_failed=self._controller_metrics.route_requests_failed,
                active_nodes=self._controller_metrics.active_nodes,
                routing_candidates=self._controller_metrics.routing_candidates,
                route_latency_sum=self._controller_metrics.route_latency_sum,
                route_latency_count=self._controller_metrics.route_latency_count,
                heartbeats_total=self._controller_metrics.heartbeats_total,
            )

    # Agent metrics methods

    def record_execution(self, success: bool, latency_seconds: float, tokens: int = 0) -> None:
        """Record an execution."""
        with self._lock:
            self._agent_metrics.executions_total += 1
            if success:
                self._agent_metrics.executions_success += 1
            else:
                self._agent_metrics.executions_failed += 1
            self._agent_metrics.execution_latency_sum += latency_seconds
            self._agent_metrics.execution_latency_count += 1
            self._agent_metrics.tokens_generated += tokens

    def record_model_load(self) -> None:
        """Record a model load."""
        with self._lock:
            self._agent_metrics.model_loads += 1

    def record_model_unload(self) -> None:
        """Record a model unload."""
        with self._lock:
            self._agent_metrics.model_unloads += 1

    def get_agent_metrics(self) -> AgentMetrics:
        """Get a snapshot of agent metrics."""
        with self._lock:
            return AgentMetrics(
                executions_total=self._agent_metrics.executions_total,
                executions_success=self._agent_metrics.executions_success,
                executions_failed=self._agent_metrics.executions_failed,
                execution_latency_sum=self._agent_metrics.execution_latency_sum,
                execution_latency_count=self._agent_metrics.execution_latency_count,
                tokens_generated=self._agent_metrics.tokens_generated,
                model_loads=self._agent_metrics.model_loads,
                model_unloads=self._agent_metrics.model_unloads,
            )

    def export_prometheus(self) -> str:
        """Export metrics in Prometheus text format."""
        controller = self.get_controller_metrics()
        agent = self.get_agent_metrics()

        lines = [
            "# HELP routeinfra_route_requests_total Total number of route requests",
            "# TYPE routeinfra_route_requests_total counter",
            f"routeinfra_route_requests_total {controller.route_requests_total}",
            "",
            "# HELP routeinfra_route_requests_success Total number of successful route requests",
            "# TYPE routeinfra_route_requests_success counter",
            f"routeinfra_route_requests_success {controller.route_requests_success}",
            "",
            "# HELP routeinfra_route_requests_failed Total number of failed route requests",
            "# TYPE routeinfra_route_requests_failed counter",
            f"routeinfra_route_requests_failed {controller.route_requests_failed}",
            "",
            "# HELP routeinfra_active_nodes Number of active nodes",
            "# TYPE routeinfra_active_nodes gauge",
            f"routeinfra_active_nodes {controller.active_nodes}",
            "",
            "# HELP routeinfra_routing_candidates Number of routing candidates",
            "# TYPE routeinfra_routing_candidates gauge",
            f"routeinfra_routing_candidates {controller.routing_candidates}",
            "",
            "# HELP routeinfra_route_latency_seconds_sum Sum of route latencies in seconds",
            "# TYPE routeinfra_route_latency_seconds_sum counter",
            f"routeinfra_route_latency_seconds_sum {controller.route_latency_sum:.6f}",
            "",
            "# HELP routeinfra_route_latency_seconds_count Count of route requests for latency tracking",
            "# TYPE routeinfra_route_latency_seconds_count counter",
            f"routeinfra_route_latency_seconds_count {controller.route_latency_count}",
            "",
            "# HELP routeinfra_heartbeats_total Total number of heartbeats received",
            "# TYPE routeinfra_heartbeats_total counter",
            f"routeinfra_heartbeats_total {controller.heartbeats_total}",
            "",
            "# HELP routeinfra_executions_total Total number of executions",
            "# TYPE routeinfra_executions_total counter",
            f"routeinfra_executions_total {agent.executions_total}",
            "",
            "# HELP routeinfra_executions_success Total number of successful executions",
            "# TYPE routeinfra_executions_success counter",
            f"routeinfra_executions_success {agent.executions_success}",
            "",
            "# HELP routeinfra_executions_failed Total number of failed executions",
            "# TYPE routeinfra_executions_failed counter",
            f"routeinfra_executions_failed {agent.executions_failed}",
            "",
            "# HELP routeinfra_execution_latency_seconds_sum Sum of execution latencies in seconds",
            "# TYPE routeinfra_execution_latency_seconds_sum counter",
            f"routeinfra_execution_latency_seconds_sum {agent.execution_latency_sum:.6f}",
            "",
            "# HELP routeinfra_execution_latency_seconds_count Count of executions for latency tracking",
            "# TYPE routeinfra_execution_latency_seconds_count counter",
            f"routeinfra_execution_latency_seconds_count {agent.execution_latency_count}",
            "",
            "# HELP routeinfra_tokens_generated_total Total number of tokens generated",
            "# TYPE routeinfra_tokens_generated_total counter",
            f"routeinfra_tokens_generated_total {agent.tokens_generated}",
            "",
            "# HELP routeinfra_model_loads_total Total number of model loads",
            "# TYPE routeinfra_model_loads_total counter",
            f"routeinfra_model_loads_total {agent.model_loads}",
            "",
            "# HELP routeinfra_model_unloads_total Total number of model unloads",
            "# TYPE routeinfra_model_unloads_total counter",
            f"routeinfra_model_unloads_total {agent.model_unloads}",
            "",
        ]

        return "\n".join(lines)
