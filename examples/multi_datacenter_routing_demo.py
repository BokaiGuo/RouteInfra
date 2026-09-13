#!/usr/bin/env python3
"""
Multi-Datacenter Routing Demo

Demonstrates RouteInfra's intelligent multi-datacenter routing with latency
awareness, load balancing, and automatic failover.

Usage:
    python examples/multi_datacenter_routing_demo.py
"""

import time
import random
from routeinfra.routing.datacenter import (
    MultiDatacenterRouter,
    DatacenterInfo,
    DatacenterStatus,
)


def simulate_latency_measurement(router, source, target):
    """Simulate RTT measurement with realistic latencies."""
    # Simulate different latencies based on regions
    latency_map = {
        ("client-west", "us-west-1"): 15.0,
        ("client-west", "us-east-1"): 65.0,
        ("client-west", "eu-west-1"): 140.0,
        ("client-east", "us-west-1"): 70.0,
        ("client-east", "us-east-1"): 12.0,
        ("client-east", "eu-west-1"): 85.0,
        ("client-eu", "us-west-1"): 150.0,
        ("client-eu", "us-east-1"): 90.0,
        ("client-eu", "eu-west-1"): 18.0,
    }

    base_latency = latency_map.get((source, target), 100.0)
    # Add small random jitter
    jitter = random.uniform(-5.0, 5.0)
    measured_latency = max(1.0, base_latency + jitter)

    router.record_latency(source, target, measured_latency)
    return measured_latency


def print_section(title):
    """Print a formatted section header."""
    print(f"\n{'=' * 80}")
    print(f"{title}")
    print('=' * 80)


def main():
    print_section("RouteInfra Multi-Datacenter Routing Demo")

    # Initialize router
    router = MultiDatacenterRouter()

    # Register datacenters
    print("\n📍 Registering datacenters...")
    datacenters = [
        DatacenterInfo(
            datacenter_id="us-west-1",
            region="us-west",
            endpoint="http://us-west-1.example.com:8000",
            status=DatacenterStatus.ACTIVE,
            load_factor=0.45,
            max_capacity=100,
        ),
        DatacenterInfo(
            datacenter_id="us-east-1",
            region="us-east",
            endpoint="http://us-east-1.example.com:8000",
            status=DatacenterStatus.ACTIVE,
            load_factor=0.30,
            max_capacity=100,
        ),
        DatacenterInfo(
            datacenter_id="eu-west-1",
            region="eu-west",
            endpoint="http://eu-west-1.example.com:8000",
            status=DatacenterStatus.ACTIVE,
            load_factor=0.60,
            max_capacity=80,
        ),
    ]

    for dc in datacenters:
        router.register_datacenter(dc)
        print(f"  ✅ {dc.datacenter_id} ({dc.region}) - Status: {dc.status.value}")

    # Simulate latency measurements
    print("\n📡 Measuring network latencies...")
    clients = ["client-west", "client-east", "client-eu"]

    for client in clients:
        for dc in datacenters:
            latency = simulate_latency_measurement(router, client, dc.datacenter_id)
            print(f"  • {client} → {dc.datacenter_id}: {latency:.1f}ms")

    # Example 1: West Coast Client
    print_section("Example 1: West Coast Client (Latency Priority)")
    print("\n🌍 Client location: us-west")
    print("📋 Request type: Chat completion")
    print()

    decision = router.route_request(
        client_region="us-west",
        request_id="req_001",
    )

    print(f"✅ Routing Decision:")
    print(f"  • Selected: {decision.selected_datacenter}")
    print(f"  • Latency: {decision.latency_ms:.1f}ms")
    print(f"  • Score: {decision.routing_score:.2f}/100")
    print(f"  • Reason: {decision.routing_reason}")
    print(f"\n📊 Alternatives:")
    for alt in decision.alternative_datacenters[:2]:
        print(f"  • {alt}")

    # Example 2: East Coast Client
    print_section("Example 2: East Coast Client (Regional Affinity)")
    print("\n🌍 Client location: us-east")
    print("📋 Request type: Code generation")
    print()

    decision = router.route_request(
        client_region="us-east",
        request_id="req_002",
    )

    print(f"✅ Routing Decision:")
    print(f"  • Selected: {decision.selected_datacenter}")
    print(f"  • Latency: {decision.latency_ms:.1f}ms")
    print(f"  • Score: {decision.routing_score:.2f}/100")
    print(f"  • Reason: {decision.routing_reason}")

    # Example 3: Datacenter Failure Scenario
    print_section("Example 3: Automatic Failover on Datacenter Degradation")
    print("\n⚠️  Simulating datacenter degradation...")

    # Mark us-west-1 as degraded
    router.update_datacenter_status("us-west-1", DatacenterStatus.DEGRADED)
    print("  • us-west-1: ACTIVE → DEGRADED")
    print()

    print("🌍 West Coast client request (same as Example 1)")
    decision = router.route_request(
        client_region="us-west",
        request_id="req_003",
    )

    print(f"\n✅ Routing Decision (after failover):")
    print(f"  • Selected: {decision.selected_datacenter}")
    print(f"  • Latency: {decision.latency_ms:.1f}ms")
    print(f"  • Score: {decision.routing_score:.2f}/100")
    print(f"  • Reason: {decision.routing_reason}")
    print(f"\n💡 Router avoided degraded datacenter automatically!")

    # Example 4: Load Balancing
    print_section("Example 4: Load-Based Routing")
    print("\n📊 Current datacenter loads:")

    # Simulate high load on us-east-1
    router.update_datacenter_load("us-east-1", 0.85)
    print("  • us-west-1: 45% (DEGRADED)")
    print("  • us-east-1: 85% (HIGH LOAD)")
    print("  • eu-west-1: 60%")
    print()

    print("🌍 East Coast client request")
    decision = router.route_request(
        client_region="us-east",
        request_id="req_004",
    )

    print(f"\n✅ Routing Decision:")
    print(f"  • Selected: {decision.selected_datacenter}")
    print(f"  • Latency: {decision.latency_ms:.1f}ms")
    print(f"  • Score: {decision.routing_score:.2f}/100")
    print(f"  • Reason: {decision.routing_reason}")
    print(f"\n💡 Note: Router may avoid overloaded datacenter despite lower latency")

    # Example 5: Draining Scenario
    print_section("Example 5: Graceful Datacenter Draining")
    print("\n🔧 Preparing us-west-1 for maintenance...")

    router.update_datacenter_status("us-west-1", DatacenterStatus.DRAINING)
    print("  • us-west-1: DEGRADED → DRAINING")
    print("  • New requests will avoid this datacenter")
    print("  • Existing requests can complete")
    print()

    print("🌍 West Coast client request")
    decision = router.route_request(
        client_region="us-west",
        request_id="req_005",
    )

    print(f"\n✅ Routing Decision:")
    print(f"  • Selected: {decision.selected_datacenter}")
    print(f"  • Latency: {decision.latency_ms:.1f}ms")
    print(f"  • Score: {decision.routing_score:.2f}/100")
    print(f"  • Reason: {decision.routing_reason}")

    # Summary
    print_section("Summary: Routing Algorithm")
    print("""
The MultiDatacenterRouter uses a weighted scoring system:

  Score = Latency (50%) + Load (30%) + Status (20%)

Key Features:
  ✅ Latency-aware: Routes to closest healthy datacenter
  ✅ Load balancing: Avoids overloaded datacenters
  ✅ Regional affinity: +20 point bonus for matching region
  ✅ Status-aware: Avoids DEGRADED/DRAINING/OFFLINE datacenters
  ✅ Automatic failover: Transparent alternative suggestions
  ✅ Staleness detection: 5-minute TTL for latency measurements
    """)

    print_section("Demo Completed!")


if __name__ == "__main__":
    main()
