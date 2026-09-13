# SPDX-License-Identifier: Apache-2.0
"""
Tests for multi-datacenter routing module.
"""

import pytest
import time

from routeinfra.routing.datacenter import (
    DatacenterInfo,
    DatacenterStatus,
    LatencyMeasurement,
    MultiDatacenterRouter,
    DatacenterRoutingDecision,
)
from routeinfra.contracts import RouteRequest, SLOConstraints


class TestDatacenterInfo:
    """Tests for DatacenterInfo dataclass."""

    def test_initialization(self):
        """Test datacenter info initializes correctly."""
        dc = DatacenterInfo(
            dc_id="us-west-1",
            region="us-west",
            endpoint="http://us-west-1.example.com:8000",
        )

        assert dc.dc_id == "us-west-1"
        assert dc.region == "us-west"
        assert dc.endpoint == "http://us-west-1.example.com:8000"
        assert dc.status == DatacenterStatus.ACTIVE
        assert dc.capacity_weight == 1.0
        assert dc.current_load == 0.0

    def test_to_dict(self):
        """Test datacenter info serialization."""
        dc = DatacenterInfo(
            dc_id="eu-central-1",
            region="eu-central",
            endpoint="http://eu-central-1.example.com:8000",
            status=DatacenterStatus.DEGRADED,
            capacity_weight=0.8,
            current_load=0.6,
        )

        dc_dict = dc.to_dict()

        assert dc_dict["dc_id"] == "eu-central-1"
        assert dc_dict["region"] == "eu-central"
        assert dc_dict["status"] == "degraded"
        assert dc_dict["capacity_weight"] == 0.8
        assert dc_dict["current_load"] == 0.6


class TestLatencyMeasurement:
    """Tests for LatencyMeasurement dataclass."""

    def test_initialization(self):
        """Test latency measurement initializes correctly."""
        measurement = LatencyMeasurement(
            source_dc="us-west-1",
            target_dc="us-east-1",
            rtt_ms=50.0,
        )

        assert measurement.source_dc == "us-west-1"
        assert measurement.target_dc == "us-east-1"
        assert measurement.rtt_ms == 50.0
        assert measurement.sample_count == 1

    def test_to_dict(self):
        """Test latency measurement serialization."""
        measurement = LatencyMeasurement(
            source_dc="us-west-1",
            target_dc="eu-central-1",
            rtt_ms=150.0,
            sample_count=10,
        )

        measurement_dict = measurement.to_dict()

        assert measurement_dict["source_dc"] == "us-west-1"
        assert measurement_dict["target_dc"] == "eu-central-1"
        assert measurement_dict["rtt_ms"] == 150.0
        assert measurement_dict["sample_count"] == 10


class TestMultiDatacenterRouter:
    """Tests for MultiDatacenterRouter."""

    def test_initialization(self):
        """Test router initializes correctly."""
        router = MultiDatacenterRouter()

        assert len(router.list_datacenters()) == 0
        assert router._default_latency_ms == 100.0

    def test_register_datacenter(self):
        """Test datacenter registration."""
        router = MultiDatacenterRouter()

        dc = DatacenterInfo(
            dc_id="us-west-1",
            region="us-west",
            endpoint="http://us-west-1.example.com:8000",
        )

        router.register_datacenter(dc)

        assert len(router.list_datacenters()) == 1
        assert router.get_datacenter("us-west-1") == dc

    def test_update_datacenter_status(self):
        """Test datacenter status updates."""
        router = MultiDatacenterRouter()

        dc = DatacenterInfo(
            dc_id="us-west-1",
            region="us-west",
            endpoint="http://us-west-1.example.com:8000",
        )
        router.register_datacenter(dc)

        # Update status
        router.update_datacenter_status(
            dc_id="us-west-1",
            status=DatacenterStatus.DEGRADED,
            current_load=0.7,
        )

        updated_dc = router.get_datacenter("us-west-1")
        assert updated_dc.status == DatacenterStatus.DEGRADED
        assert updated_dc.current_load == 0.7

    def test_update_nonexistent_datacenter_raises(self):
        """Test updating nonexistent datacenter raises error."""
        router = MultiDatacenterRouter()

        with pytest.raises(ValueError, match="not registered"):
            router.update_datacenter_status("nonexistent", status=DatacenterStatus.OFFLINE)

    def test_record_latency(self):
        """Test latency recording."""
        router = MultiDatacenterRouter()

        router.record_latency(
            source_dc="us-west-1",
            target_dc="us-east-1",
            rtt_ms=50.0,
        )

        latency = router.get_latency("us-west-1", "us-east-1")
        assert latency == 50.0

    def test_get_latency_same_datacenter(self):
        """Test latency for same datacenter is zero."""
        router = MultiDatacenterRouter()

        latency = router.get_latency("us-west-1", "us-west-1")
        assert latency == 0.0

    def test_get_latency_no_measurement_uses_default(self):
        """Test latency fallback to default when no measurement."""
        router = MultiDatacenterRouter()

        latency = router.get_latency("us-west-1", "eu-central-1")
        assert latency == 100.0  # Default

    def test_get_latency_stale_measurement_uses_default(self):
        """Test stale latency measurements fall back to default."""
        router = MultiDatacenterRouter()

        # Record old measurement (6 minutes ago)
        old_time = time.time() - 360
        measurement = LatencyMeasurement(
            source_dc="us-west-1",
            target_dc="us-east-1",
            rtt_ms=50.0,
            measured_at=old_time,
        )
        router._latency_table[("us-west-1", "us-east-1")] = measurement

        # Should use default because measurement is stale
        latency = router.get_latency("us-west-1", "us-east-1")
        assert latency == 100.0

    def test_route_selects_only_active_datacenter(self):
        """Test routing selects active datacenter."""
        router = MultiDatacenterRouter()

        dc = DatacenterInfo(
            dc_id="us-west-1",
            region="us-west",
            endpoint="http://us-west-1.example.com:8000",
            status=DatacenterStatus.ACTIVE,
        )
        router.register_datacenter(dc)

        request = RouteRequest(
            request_id="test-1",
            model_group="llama-3.1-8b",
            prompt="test prompt",
            input_tokens=100,
            output_tokens=50,
            slo=SLOConstraints(),
        )

        decision = router.route(request)

        assert decision.selected_dc == "us-west-1"
        assert decision.endpoint == "http://us-west-1.example.com:8000"
        assert decision.score > 0

    def test_route_no_active_datacenters_raises(self):
        """Test routing raises when no active datacenters."""
        router = MultiDatacenterRouter()

        dc = DatacenterInfo(
            dc_id="us-west-1",
            region="us-west",
            endpoint="http://us-west-1.example.com:8000",
            status=DatacenterStatus.OFFLINE,
        )
        router.register_datacenter(dc)

        request = RouteRequest(
            request_id="test-1",
            model_group="llama-3.1-8b",
            prompt="test prompt",
            input_tokens=100,
            output_tokens=50,
            slo=SLOConstraints(),
        )

        with pytest.raises(ValueError, match="No active datacenters"):
            router.route(request)

    def test_route_prefers_low_latency(self):
        """Test routing prefers low latency datacenter."""
        router = MultiDatacenterRouter()

        dc_west = DatacenterInfo(
            dc_id="us-west-1",
            region="us-west",
            endpoint="http://us-west-1.example.com:8000",
        )
        dc_east = DatacenterInfo(
            dc_id="us-east-1",
            region="us-east",
            endpoint="http://us-east-1.example.com:8000",
        )
        router.register_datacenter(dc_west)
        router.register_datacenter(dc_east)

        # Record latencies from client
        router.record_latency("client", "us-west-1", rtt_ms=20.0)
        router.record_latency("client", "us-east-1", rtt_ms=80.0)

        request = RouteRequest(
            request_id="test-1",
            model_group="llama-3.1-8b",
            prompt="test prompt",
            input_tokens=100,
            output_tokens=50,
            slo=SLOConstraints(),
        )

        decision = router.route(request, source_dc="client")

        # Should prefer us-west-1 due to lower latency
        assert decision.selected_dc == "us-west-1"
        assert decision.latency_ms == 20.0

    def test_route_prefers_low_load(self):
        """Test routing prefers low load datacenter."""
        router = MultiDatacenterRouter()

        dc_loaded = DatacenterInfo(
            dc_id="us-west-1",
            region="us-west",
            endpoint="http://us-west-1.example.com:8000",
            current_load=0.9,  # High load
        )
        dc_idle = DatacenterInfo(
            dc_id="us-west-2",
            region="us-west",
            endpoint="http://us-west-2.example.com:8000",
            current_load=0.1,  # Low load
        )
        router.register_datacenter(dc_loaded)
        router.register_datacenter(dc_idle)

        request = RouteRequest(
            request_id="test-1",
            model_group="llama-3.1-8b",
            prompt="test prompt",
            input_tokens=100,
            output_tokens=50,
            slo=SLOConstraints(),
        )

        decision = router.route(request)

        # Should prefer us-west-2 due to lower load
        assert decision.selected_dc == "us-west-2"

    def test_route_respects_regional_affinity(self):
        """Test routing respects regional affinity preference."""
        router = MultiDatacenterRouter()

        dc_west = DatacenterInfo(
            dc_id="us-west-1",
            region="us-west",
            endpoint="http://us-west-1.example.com:8000",
        )
        dc_eu = DatacenterInfo(
            dc_id="eu-central-1",
            region="eu-central",
            endpoint="http://eu-central-1.example.com:8000",
        )
        router.register_datacenter(dc_west)
        router.register_datacenter(dc_eu)

        request = RouteRequest(
            request_id="test-1",
            model_group="llama-3.1-8b",
            prompt="test prompt",
            input_tokens=100,
            output_tokens=50,
            slo=SLOConstraints(),
        )

        # Without preference, both are equal
        decision = router.route(request, preferred_region="eu-central")

        # Should prefer eu-central-1 due to regional affinity
        assert decision.selected_dc == "eu-central-1"
        assert "region affinity" in " ".join(decision.reasons)

    def test_route_includes_alternatives(self):
        """Test routing decision includes alternatives."""
        router = MultiDatacenterRouter()

        for i in range(3):
            dc = DatacenterInfo(
                dc_id=f"dc-{i}",
                region="us-west",
                endpoint=f"http://dc-{i}.example.com:8000",
            )
            router.register_datacenter(dc)

        request = RouteRequest(
            request_id="test-1",
            model_group="llama-3.1-8b",
            prompt="test prompt",
            input_tokens=100,
            output_tokens=50,
            slo=SLOConstraints(),
        )

        decision = router.route(request)

        # Should have alternatives
        assert len(decision.alternatives) == 2  # Other 2 DCs

    def test_route_avoids_draining_datacenter(self):
        """Test routing avoids draining datacenter."""
        router = MultiDatacenterRouter()

        dc_draining = DatacenterInfo(
            dc_id="us-west-1",
            region="us-west",
            endpoint="http://us-west-1.example.com:8000",
            status=DatacenterStatus.DRAINING,
        )
        dc_active = DatacenterInfo(
            dc_id="us-west-2",
            region="us-west",
            endpoint="http://us-west-2.example.com:8000",
            status=DatacenterStatus.ACTIVE,
        )
        router.register_datacenter(dc_draining)
        router.register_datacenter(dc_active)

        request = RouteRequest(
            request_id="test-1",
            model_group="llama-3.1-8b",
            prompt="test prompt",
            input_tokens=100,
            output_tokens=50,
            slo=SLOConstraints(),
        )

        decision = router.route(request)

        # Should select active datacenter, not draining
        assert decision.selected_dc == "us-west-2"

    def test_route_allows_degraded_datacenter(self):
        """Test routing allows degraded datacenter."""
        router = MultiDatacenterRouter()

        dc_degraded = DatacenterInfo(
            dc_id="us-west-1",
            region="us-west",
            endpoint="http://us-west-1.example.com:8000",
            status=DatacenterStatus.DEGRADED,
        )
        router.register_datacenter(dc_degraded)

        request = RouteRequest(
            request_id="test-1",
            model_group="llama-3.1-8b",
            prompt="test prompt",
            input_tokens=100,
            output_tokens=50,
            slo=SLOConstraints(),
        )

        decision = router.route(request)

        # Should allow degraded datacenter if no better option
        assert decision.selected_dc == "us-west-1"
        assert "degraded" in " ".join(decision.reasons)

    def test_decision_to_dict(self):
        """Test routing decision serialization."""
        decision = DatacenterRoutingDecision(
            selected_dc="us-west-1",
            endpoint="http://us-west-1.example.com:8000",
            score=95.0,
            latency_ms=25.0,
            reasons=["low latency", "low load"],
            alternatives=[("us-east-1", 80.0), ("eu-central-1", 70.0)],
        )

        decision_dict = decision.to_dict()

        assert decision_dict["selected_dc"] == "us-west-1"
        assert decision_dict["endpoint"] == "http://us-west-1.example.com:8000"
        assert decision_dict["score"] == 95.0
        assert decision_dict["latency_ms"] == 25.0
        assert len(decision_dict["reasons"]) == 2
        assert len(decision_dict["alternatives"]) == 2
