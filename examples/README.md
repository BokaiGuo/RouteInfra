# RouteInfra Examples

This directory contains example scripts demonstrating RouteInfra features.

---

## Legacy Examples (v0.1.0 - v0.2.0)

| Example | Description |
|---------|-------------|
| `offline.py` | Offline inference using `routeinfra-infer` CLI |
| `benchmark.py` | Performance benchmarking using `routeinfra-benchmark` CLI |
| `unified_infer.py` | Unified inference supporting multiple engines |

---

## v0.3.0 Examples (New)

### 1. Speculative Decoding Demo

Demonstrates 1.5-2.5x speedup using draft-then-verify strategy.

```bash
# Install dependencies
pip install transformers torch

# Run demo (downloads models on first run)
python examples/speculative_decoding_demo.py
```

**What it demonstrates:**
- Loading draft (0.5B) and target (1.5B) models
- Configuring speculative decoding parameters
- Generating text with adaptive verification
- Monitoring acceptance rates and speedup

**Expected output:**
```
✅ Speculative decoder initialized

Example 1: Explain quantum computing in simple terms:
================================================================================

📝 Generated text:
Quantum computing uses quantum mechanical phenomena like superposition...

📊 Statistics:
  • Acceptance rate: 68.5%
  • Average tokens per step: 2.74
  • Estimated speedup: 2.19x
```

---

### 2. Multi-Datacenter Routing Demo

Demonstrates intelligent routing across distributed datacenters.

```bash
# No additional dependencies required
python examples/multi_datacenter_routing_demo.py
```

**What it demonstrates:**
- Datacenter registration and status management
- Latency-aware routing (50% weight)
- Load balancing (30% weight)
- Automatic failover on datacenter degradation
- Regional affinity bonuses

**Example scenarios:**
1. Latency-optimized routing (West Coast → us-west-1)
2. Regional affinity (East Coast → us-east-1 preferred)
3. Automatic failover (degraded datacenter avoided)
4. Load-based routing (high load → alternative DC)
5. Graceful draining for maintenance

---

### 3. Distributed Tracing Demo

Demonstrates OpenTelemetry integration for observability.

```bash
# Install tracing dependencies
pip install opentelemetry-api opentelemetry-sdk opentelemetry-exporter-jaeger

# Console export (development)
python examples/distributed_tracing_demo.py --backend console

# Jaeger export (production)
# Start Jaeger first:
docker run -d -p 16686:16686 -p 14268:14268 jaegertracing/all-in-one:latest

# Run demo
python examples/distributed_tracing_demo.py --backend jaeger

# View traces at http://localhost:16686
```

**What it demonstrates:**
- Manual span creation with context managers
- Automatic tracing with `@trace_request` decorator
- W3C Trace Context propagation across services
- Exception capture in traces
- Performance overhead measurement (<1%)

---

## Feature Comparison

### Speculative Decoding

**Best for:**
- Chatbot/assistant workloads (repetitive patterns)
- Code generation (syntax constraints)
- Translation tasks
- Scenarios where draft model quality is high (>60% acceptance)

**Not ideal for:**
- Highly creative generation
- Very short sequences (<50 tokens)
- Single-token requests

**Performance:**
- Best case: 2.5x speedup (80%+ acceptance rate)
- Typical: 1.5-2.0x speedup (60-70% acceptance)
- Overhead: ~10μs per span, ~5μs context propagation

---

### Multi-Datacenter Routing

**Best for:**
- Multi-region deployments
- Latency-sensitive applications
- High-availability requirements
- Load balancing across datacenters

**Routing algorithm:**
```python
score = (
    latency_score * 0.5 +      # 50% - prefer low latency
    load_score * 0.3 +          # 30% - prefer low load
    status_score * 0.2          # 20% - prefer healthy DCs
)

if client_region == dc.region:
    score += 20.0               # Regional affinity bonus
```

---

### Distributed Tracing

**Best for:**
- Production observability
- Performance debugging
- Cross-service request tracking
- SLA monitoring

**Performance:**
- Span creation: ~10μs overhead
- Context injection: ~5μs overhead
- Total overhead: <1% with 10% sampling
- Zero overhead when disabled

---

## Common Patterns

### Pattern 1: Speculative Decoding Configuration

```python
from routeinfra.native.speculative import SpeculativeDecoder, SpeculativeConfig

# Conservative (higher quality, lower speedup)
config = SpeculativeConfig(
    num_speculative_tokens=2,
    target_acceptance_rate=0.8,  # 80% acceptance
    use_margin_aware=True,
)

decoder = SpeculativeDecoder(draft_model, target_model, config)
```

### Pattern 2: Multi-DC Router Setup

```python
from routeinfra.routing import MultiDatacenterRouter, DatacenterInfo

router = MultiDatacenterRouter()

# Register datacenters
for dc in datacenters:
    router.register_datacenter(dc)

# Measure latencies (production: use actual RTT probes)
router.record_latency("client", "us-west-1", 15.0)

# Route request
decision = router.route_request(
    client_region="us-west",
    request_id="req_123",
)
```

### Pattern 3: Tracing Setup

```python
from routeinfra.tracing import setup_tracing, get_tracer, trace_request

# One-time initialization
setup_tracing(
    service_name="my-service",
    sampling_rate=0.1,  # 10% sampling
    export_backend="jaeger",
)

# Decorator-based (easiest)
@trace_request("my_function")
def my_function():
    pass
```

---

## Troubleshooting

### Speculative Decoding

**Problem:** Low acceptance rate (<40%)
- **Solution:** Use a better draft model or reduce `num_speculative_tokens`

**Problem:** Slower than baseline
- **Solution:** Use smaller draft model (0.5B or smaller)

### Multi-DC Routing

**Problem:** Unexpected datacenter selection
- **Solution:** Ensure `record_latency()` called for all routes

**Problem:** Not failing over on degraded DC
- **Solution:** Call `update_datacenter_status()` when detecting issues

### Distributed Tracing

**Problem:** Traces not exported
- **Solution:** Install deps and verify Jaeger at http://localhost:16686

**Problem:** High overhead (>5%)
- **Solution:** Reduce sampling_rate to 0.05-0.1 (5-10%)

---

## CLI Tools

After installation, use these CLI commands:

```bash
# Offline inference
routeinfra-infer --model MODEL_ID --framework fusion_infer

# Benchmarking
routeinfra-benchmark --model MODEL_ID --scenario chat_short

# Generate capability receipt
routeinfra-generate-receipt --engine vllm --model MODEL_ID
```

---

## Next Steps

After running these examples:

1. **Benchmark on your workload**: Test speculative decoding acceptance rates
2. **Measure real latencies**: Use actual RTT measurements for routing
3. **Integrate tracing**: Add to your production services
4. **Combine features**: Use all three together for maximum benefit

See the main documentation:
- [RELEASE_v0.3.0.md](../docs/RELEASE_v0.3.0.md) - Full release notes
- [README.md](../README.md) - Project overview
- [BENCHMARK.md](../BENCHMARK.md) - Performance analysis

---

**RouteInfra v0.3.0** | Apache 2.0 License
