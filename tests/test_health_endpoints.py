# SPDX-License-Identifier: Apache-2.0
"""Tests for Kubernetes health check endpoints."""

from datetime import timedelta
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from routeinfra.api.agent import create_agent_app
from routeinfra.api.controller import create_controller_app
from routeinfra.agent import AgentService
from routeinfra.control import ControllerService
from routeinfra.control.security import PlanSigner
from routeinfra.routing.planner import EvidenceRouter


@pytest.fixture
def mock_store():
    store = Mock()
    store.register_model = Mock()
    store.put_capability = Mock()
    store.put_quality = Mock()
    store.put_route_receipt = Mock()
    return store


@pytest.fixture
def controller_service(mock_store):
    signer = PlanSigner(secret=b"test-secret-key-with-at-least-32-bytes-for-hmac")
    router = EvidenceRouter()
    return ControllerService(
        store=mock_store,
        signer=signer,
        router=router,
        heartbeat_timeout=timedelta(seconds=30),
    )


@pytest.fixture
def agent_service():
    signer = PlanSigner(secret=b"test-secret-key-with-at-least-32-bytes-for-hmac")
    lifecycle = Mock()
    return AgentService(
        node_id="test-node",
        signer=signer,
        lifecycle=lifecycle,
    )


class TestControllerHealthEndpoints:
    def test_healthz_endpoint(self, controller_service):
        app = create_controller_app(controller_service)
        client = TestClient(app)
        response = client.get("/healthz")
        assert response.status_code == 200
        assert response.json() == {"status": "ok", "component": "routeinfra-controller"}

    def test_liveness_endpoint(self, controller_service):
        app = create_controller_app(controller_service)
        client = TestClient(app)
        response = client.get("/health/live")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "alive"
        assert data["component"] == "routeinfra-controller"

    def test_readiness_endpoint_not_ready(self, controller_service):
        app = create_controller_app(controller_service)
        client = TestClient(app)
        response = client.get("/health/ready")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "not_ready"
        assert data["active_nodes"] == 0
        assert data["routing_candidates"] == 0

    def test_readiness_endpoint_ready_with_nodes(self, controller_service):
        # Register a heartbeat
        controller_service.heartbeat(
            node_id="node-1",
            endpoint="http://localhost:8081",
            free_memory_bytes=1024 * 1024 * 1024,
        )

        app = create_controller_app(controller_service)
        client = TestClient(app)
        response = client.get("/health/ready")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ready"
        assert data["active_nodes"] == 1
        assert data["routing_candidates"] >= 0


class TestAgentHealthEndpoints:
    def test_healthz_endpoint(self, agent_service):
        load = Mock()
        invoke = Mock()
        app = create_agent_app(agent_service, load=load, invoke=invoke)
        client = TestClient(app)
        response = client.get("/healthz")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["component"] == "routeinfra-agent"
        assert data["node_id"] == "test-node"

    def test_liveness_endpoint(self, agent_service):
        load = Mock()
        invoke = Mock()
        app = create_agent_app(agent_service, load=load, invoke=invoke)
        client = TestClient(app)
        response = client.get("/health/live")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "alive"
        assert data["component"] == "routeinfra-agent"
        assert data["node_id"] == "test-node"

    def test_readiness_endpoint(self, agent_service):
        load = Mock()
        invoke = Mock()
        app = create_agent_app(agent_service, load=load, invoke=invoke)
        client = TestClient(app)
        response = client.get("/health/ready")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ready"
        assert data["component"] == "routeinfra-agent"
        assert data["node_id"] == "test-node"
