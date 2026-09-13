# Dynamic Batching Implementation

## Overview

Iteration-level dynamic batching that monitors GPU utilization and adjusts batch sizes in real-time to maximize throughput. This is a core optimization feature for RouteInfra v0.3.0.

## Architecture

### Components

1. **DynamicBatchingController** (`routeinfra/native/scheduler/dynamic_batching.py`)
   - Monitors GPU compute and memory utilization via NVML
   - Adjusts `prefill_tokens` and `decode_batch_size` dynamically
   - Uses exponential moving average (EMA) for stable adjustments
   - Enforces min/max bounds to prevent extreme adjustments

2. **Integration** (`routeinfra/native/pipeline/prefill_decode.py`)
   - Optional `enable_dynamic_batching` flag in PrefillDecodeEngine
   - Adjusts batch sizes before each iteration
   - Provides statistics via `get_dynamic_batching_stats()`

## How It Works

### Algorithm

1. **Monitor**: Sample GPU utilization every iteration using NVML
2. **Smooth**: Apply exponential moving average (alpha=0.3) to reduce noise
3. **Decide**: Compare smoothed utilization against target (default 70%)
4. **Adjust**: Scale batch sizes up/down by 10% increments
5. **Enforce**: Respect min/max bounds and adjustment intervals

### Adjustment Logic

```
If GPU util < (target - tolerance):
    # GPU underutilized - increase batch size
    new_size = current_size * 1.1
    
If GPU util > (target + tolerance):
    # GPU overloaded - decrease batch size
    new_size = current_size * 0.9
    
Otherwise:
    # In target range - no change
```

### Key Parameters

- **target_util**: 0.7 (70% GPU compute utilization)
- **tolerance**: 0.1 (adjust if outside 60-80% range)
- **adjustment_interval**: 1.0s (minimum time between adjustments)
- **ema_alpha**: 0.3 (smoothing factor for moving average)
- **min/max bounds**: Prevent extreme adjustments

## Usage

### Basic Usage

```python
from routeinfra.native.pipeline.prefill_decode import PrefillDecodeEngine

engine = PrefillDecodeEngine(
    model,
    tokenizer,
    enable_dynamic_batching=True  # Enable dynamic batching
)
```

### Configuration

```python
engine = PrefillDecodeEngine(
    model,
    tokenizer,
    enable_dynamic_batching=True,
    dynamic_batching_config={
        'target_util': 0.75,        # Target 75% GPU utilization
        'tolerance': 0.05,          # Adjust if outside 70-80%
        'adjustment_interval': 0.5, # Check every 0.5 seconds
        'min_prefill_tokens': 4096,
        'max_prefill_tokens': 16384,
        'min_decode_batch_size': 128,
        'max_decode_batch_size': 512,
    }
)
```

### Monitoring

```python
# Get statistics
stats = engine.get_dynamic_batching_stats()
print(f"Current prefill tokens: {stats['current_prefill_tokens']}")
print(f"Current decode batch: {stats['current_decode_batch_size']}")
print(f"Avg GPU util: {stats['avg_gpu_utilization']:.2%}")
print(f"Total adjustments: {stats['total_adjustments']}")
```

## Expected Performance Gains

**Target**: 1.2-1.4x GPU utilization improvement

- GPU utilization increase: 1.2-1.4x
- Latency P50 improvement: 15-20%
- Latency P99 improvement: 10-15%
- No throughput degradation

**Status**: Implementation complete, benchmark validation pending

## Implementation Details

### Files

- **Core**: `routeinfra/native/scheduler/dynamic_batching.py`
- **Integration**: `routeinfra/native/pipeline/prefill_decode.py`
- **Tests**: `tests/unit/native/scheduler/test_dynamic_batching.py`

### Test Coverage

8 comprehensive tests covering:
- Initialization and cleanup
- GPU utilization tracking
- Batch size increase on low utilization
- Batch size decrease on high utilization
- Min/max bounds enforcement
- No adjustment without activity
- Statistics collection
- Graceful fallback when NVML unavailable

All tests passing ✅

## Limitations and Future Work

### Current Limitations

1. **NVML Dependency**: Requires NVIDIA GPU with NVML support
2. **Fixed Intervals**: Adjustments happen at fixed intervals (not event-driven)
3. **Single GPU**: Only monitors device_id=0
4. **Conservative**: 10% increments to avoid instability

### Future Enhancements

1. **Multi-GPU Support**: Monitor and adjust each GPU independently
2. **Event-Driven**: React immediately to utilization changes
3. **ML-Based**: Learn optimal batch sizes from historical data
4. **Memory-Aware**: Factor in memory utilization alongside compute
5. **Request-Level**: Adjust per-request batch composition

## Benchmarking

Benchmark validation is the next step (Week 4 of v0.3.0 roadmap). Expected workflow:

1. Run baseline benchmarks without dynamic batching
2. Run benchmarks with dynamic batching enabled
3. Compare throughput, latency P50/P99, and GPU utilization
4. Validate 1.2-1.4x improvement target
5. Document findings in v0.3.0 release notes

## Related Documentation

- [v0.3.0 Progress Tracker](v0.3.0_PROGRESS.md)
- [Prefill-Decode Architecture](ARCHITECTURE.md)
- [KV Cache Optimization Guide](KV_CACHE_OPTIMIZATION.md)
