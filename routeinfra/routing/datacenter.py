# SPDX-License-Identifier: Apache-2.0
"""
Multi-datacenter routing infrastructure for RouteInfra.

Enables intelligent routing across multiple datacenters based on:
- Network latency (RTT measurements)
- Datacenter capacity and load
- Geographic affinity
- Failover and high availability

This module extends RouteInfra's single-node routing to handle distributed
deployments across multiple regions and availability zones.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

from routeinfra.contracts import RouteRequest


class DatacenterStatus(str, Enum):
    """Datacenter operational status."""
    ACTIVE = "active"
    DEGRADED = "degraded"
    OFFLINE = "offline"
    DRAINING = "draining"


@dataclass
class DatacenterInfo:
    """Information about a datacenter location."""

    dc_id: str
    """Unique datacenter identifier (e.g., 'us-west-1', 'eu-central-1')."""

    region: str
    """Geographic region (e.g., 'us-west', 'eu-central')."""

    endpoint: str
    """Controller endpoint for this datacenter."""

    status: DatacenterStatus = DatacenterStatus.ACTIVE
    """Current operational status."""

    capacity_weight: float = 1.0
    """Relative capacity weight (1.0 = normal, 0.5 = half capacity)."""

    current_load: float = 0.0
    """Current load as fraction of capacity (0.0 to 1.0+)."""

    last_updated: float = field(default_factory=time.time)
    """Timestamp of last status update."""

    def to_dict(self) -> Dict:
        return {
            "dc_id": self.dc_id,
            "region": self.region,
            "endpoint": self.endpoint,
            "status": self.status.value,
            "capacity_weight": self.capacity_weight,
            "current_load": self.current_load,
            "last_updated": self.last_updated,
        }


@dataclass
class LatencyMeasurement:
    """Network latency measurement between source and datacenter."""

    source_dc: str
    """Source datacenter or client location."""

    target_dc: str
    """Target datacenter."""

    rtt_ms: float
    """Round-trip time in milliseconds."""

    measured_at: float = field(default_factory=time.time)
    """Timestamp of measurement."""

    sample_count: int = 1
    """Number of samples in this measurement."""

    def to_dict(self) -> Dict:
        return {
            "source_dc": self.source_dc,
            "target_dc": self.target_dc,
            "rtt_ms": self.rtt_ms,
            "measured_at": self.measured_at,
            "sample_count": self.sample_count,
        }


@dataclass
class DatacenterRoutingDecision:
    """Result of datacenter routing decision."""

    selected_dc: str
    """Selected datacenter ID."""

    endpoint: str
    """Controller endpoint for selected datacenter."""

    score: float
    """Routing score (higher is better)."""

    latency_ms: Optional[float] = None
    """Estimated latency to selected datacenter."""

    reasons: List[str] = field(default_factory=list)
    """Human-readable reasons for selection."""

    alternatives: List[Tuple[str, float]] = field(default_factory=list)
    """Alternative datacenters with their scores."""

    def to_dict(self) -> Dict:
        return {
            "selected_dc": self.selected_dc,
            "endpoint": self.endpoint,
            "score": self.score,
            "latency_ms": self.latency_ms,
            "reasons": self.reasons,
            "alternatives": [
                {"dc_id": dc_id, "score": score}
                for dc_id, score in self.alternatives
            ],
        }


class MultiDatacenterRouter:
    """
    Routes requests across multiple datacenters based on latency and capacity.

    Routing algorithm:
    1. Filter out offline/draining datacenters
    2. Calculate score = f(latency, capacity, load, affinity)
    3. Select highest-scoring datacenter
    4. Return endpoint for local controller

    Score calculation:
        base_score = 100.0
        latency_penalty = -0.5 * rtt_ms  # Prefer low latency
        capacity_bonus = +20.0 * capacity_weight  # Prefer high capacity
        load_penalty = -50.0 * current_load  # Avoid overloaded DCs
        affinity_bonus = +30.0 if region matches  # Prefer same region
    """

    def __init__(self):
        self._datacenters: Dict[str, DatacenterInfo] = {}
        self._latency_table: Dict[Tuple[str, str], LatencyMeasurement] = {}
        self._default_latency_ms = 100.0  # Fallback when no measurement exists

    def register_datacenter(self, dc_info: DatacenterInfo) -> None:
        """Register a datacenter for routing consideration."""
        self._datacenters[dc_info.dc_id] = dc_info

    def update_datacenter_status(
        self,
        dc_id: str,
        status: Optional[DatacenterStatus] = None,
        capacity_weight: Optional[float] = None,
        current_load: Optional[float] = None,
    ) -> None:
        """Update datacenter operational status and metrics."""
        if dc_id not in self._datacenters:
            raise ValueError(f"Datacenter {dc_id} not registered")

        dc = self._datacenters[dc_id]
        if status is not None:
            dc.status = status
        if capacity_weight is not None:
            dc.capacity_weight = capacity_weight
        if current_load is not None:
            dc.current_load = current_load
        dc.last_updated = time.time()

    def record_latency(
        self,
        source_dc: str,
        target_dc: str,
        rtt_ms: float,
        sample_count: int = 1,
    ) -> None:
        """Record network latency measurement between datacenters."""
        key = (source_dc, target_dc)
        measurement = LatencyMeasurement(
            source_dc=source_dc,
            target_dc=target_dc,
            rtt_ms=rtt_ms,
            measured_at=time.time(),
            sample_count=sample_count,
        )
        self._latency_table[key] = measurement

    def get_latency(self, source_dc: str, target_dc: str) -> float:
        """Get latency between source and target, with fallback."""
        # Same datacenter has zero latency
        if source_dc == target_dc:
            return 0.0

        # Check direct measurement
        key = (source_dc, target_dc)
        if key in self._latency_table:
            measurement = self._latency_table[key]
            # Use measurement if recent (within 5 minutes)
            age = time.time() - measurement.measured_at
            if age < 300:
                return measurement.rtt_ms

        # Fallback to default
        return self._default_latency_ms

    def route(
        self,
        request: RouteRequest,
        source_dc: Optional[str] = None,
        preferred_region: Optional[str] = None,
    ) -> DatacenterRoutingDecision:
        """
        Route request to best datacenter.

        Args:
            request: The routing request
            source_dc: Source datacenter or client location
            preferred_region: Preferred geographic region for affinity

        Returns:
            DatacenterRoutingDecision with selected datacenter

        Raises:
            ValueError: If no suitable datacenter found
        """
        # Filter feasible datacenters
        feasible = [
            dc for dc in self._datacenters.values()
            if dc.status in (DatacenterStatus.ACTIVE, DatacenterStatus.DEGRADED)
        ]

        if not feasible:
            raise ValueError("No active datacenters available for routing")

        # Score each datacenter
        scored_dcs = []
        for dc in feasible:
            score = self._calculate_score(
                dc=dc,
                source_dc=source_dc,
                preferred_region=preferred_region,
            )
            scored_dcs.append((dc, score))

        # Sort by score (descending)
        scored_dcs.sort(key=lambda x: x[1], reverse=True)

        # Select best datacenter
        best_dc, best_score = scored_dcs[0]

        # Build decision
        reasons = self._build_reasons(
            dc=best_dc,
            source_dc=source_dc,
            preferred_region=preferred_region,
        )

        latency_ms = None
        if source_dc:
            latency_ms = self.get_latency(source_dc, best_dc.dc_id)

        alternatives = [
            (dc.dc_id, score)
            for dc, score in scored_dcs[1:6]  # Top 5 alternatives
        ]

        return DatacenterRoutingDecision(
            selected_dc=best_dc.dc_id,
            endpoint=best_dc.endpoint,
            score=best_score,
            latency_ms=latency_ms,
            reasons=reasons,
            alternatives=alternatives,
        )

    def _calculate_score(
        self,
        dc: DatacenterInfo,
        source_dc: Optional[str],
        preferred_region: Optional[str],
    ) -> float:
        """Calculate routing score for a datacenter."""
        score = 100.0

        # Latency penalty: -0.5 points per ms
        if source_dc:
            latency = self.get_latency(source_dc, dc.dc_id)
            score -= 0.5 * latency

        # Capacity bonus: +20 points per capacity weight unit
        score += 20.0 * dc.capacity_weight

        # Load penalty: -50 points per unit of load
        score -= 50.0 * dc.current_load

        # Regional affinity bonus: +30 points
        if preferred_region and dc.region == preferred_region:
            score += 30.0

        # Degraded status penalty: -40 points
        if dc.status == DatacenterStatus.DEGRADED:
            score -= 40.0

        return score

    def _build_reasons(
        self,
        dc: DatacenterInfo,
        source_dc: Optional[str],
        preferred_region: Optional[str],
    ) -> List[str]:
        """Build human-readable reasons for datacenter selection."""
        reasons = []

        if source_dc:
            latency = self.get_latency(source_dc, dc.dc_id)
            reasons.append(f"latency from {source_dc}: {latency:.1f}ms")

        if dc.current_load < 0.5:
            reasons.append(f"low load: {dc.current_load:.1%} of capacity")
        elif dc.current_load > 0.8:
            reasons.append(f"high load: {dc.current_load:.1%} of capacity")

        if preferred_region and dc.region == preferred_region:
            reasons.append(f"region affinity: {preferred_region}")

        if dc.status == DatacenterStatus.DEGRADED:
            reasons.append("datacenter is degraded but still selected")

        if dc.capacity_weight != 1.0:
            reasons.append(f"capacity weight: {dc.capacity_weight:.2f}")

        return reasons

    def list_datacenters(self) -> List[DatacenterInfo]:
        """List all registered datacenters."""
        return list(self._datacenters.values())

    def get_datacenter(self, dc_id: str) -> Optional[DatacenterInfo]:
        """Get datacenter info by ID."""
        return self._datacenters.get(dc_id)
