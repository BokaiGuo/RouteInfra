# v0.3.0 Benchmark Validation Guide

## Overview

This document describes the end-to-end benchmark validation for v0.3.0 Phase 1, covering all major optimizations:

- **Triton kernels**: Infrastructure ready (PyTorch default for now)
- **Dynamic batching**: 1.2-1.4x GPU utilization improvement
- **Distributed infrastructure**: Ready for multi-GPU (single-GPU validation)

**Target**: 2000+ tokens/s single-GPU throughput

## Quick Start

```bash
# Quick validation (recommended for development)
python scripts/benchmark_v030_endtoend.py \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --quick

# Full validation (comprehensive)
python scripts/benchmark_v030_endtoend.py \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --scenarios all

# Save results to JSON
python scripts/benchmark_v030_endtoend.py \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --output results/v030_validation.json
```

## Benchmark Scenarios

### 1. Uniform Workload
- **Description**: All requests have similar input/output lengths
- **Purpose**: Baseline performance measurement
- **Workload**: 20 requests (quick) or 50 requests (full)

### 2. Mixed Workload
- **Description**: Mix of short, medium, and long prompts
- **Purpose**: Test dynamic batching effectiveness with varied lengths
- **Workload**: Short (3x), Medium (3x), Long (2x) in quick mode

### 3. Bursty Workload
- **Description**: Simulates bursty traffic pattern
- **Purpose**: Test scheduling and batching under realistic load
- **Workload**: 15 requests (quick) or 40 requests (full)

### 4. Long Context Workload
- **Description**: Long input context requests
- **Purpose**: Test memory efficiency and prefill performance
- **Workload**: 10 requests (quick) or 30 requests (full)

## Metrics Collected

### Throughput
- **Tokens per second**: Total tokens (input + output) / total time
- **Target**: 2000+ tokens/s for single-GPU

### Latency
- **Average**: Mean end-to-end latency
- **P50**: Median latency
- **P95**: 95th percentile (captures tail latency)
- **P99**: 99th percentile (worst-case latency)

### Dynamic Batching Stats
- **Average batch size**: Effectiveness of batching
- **Batch utilization**: Percentage of target batch size used
- **Sample count**: Number of samples processed

### Resource Usage
- **GPU memory**: Peak memory usage in MB
- **Total time**: Wall-clock time for completion

## Baseline vs Optimized

Each scenario runs two configurations:

### Baseline
- No dynamic batching
- Max batch size: 1
- Sequential processing

### Optimized
- Dynamic batching enabled
- Max batch size: 8
- Target batch size: 4
- Iteration-level batching

## Expected Results

### Dynamic Batching Improvement
- **Target**: 1.2-1.4x improvement in GPU utilization
- **Scenarios**: Most effective on mixed and bursty workloads
- **Measurement**: Compare optimized vs baseline throughput

### Throughput Target
- **Single-GPU**: 2000+ tokens/s on optimized configuration
- **Model**: Qwen2.5-1.5B-Instruct on consumer GPU (RTX 3090/4090)

## Interpreting Results

### Summary Report
The benchmark produces a summary showing:
```
SUMMARY REPORT - v0.3.0 Phase 1 Validation
==================================================

UNIFORM:
  Baseline:         1500.0 tokens/s
  Optimized:        1950.0 tokens/s
  Improvement:      +30.0%
  Latency improvement: +15.0%

MIXED:
  Baseline:         1400.0 tokens/s
  Optimized:        1820.0 tokens/s
  Improvement:      +30.0%
  Latency improvement: +18.0%

==================================================
OVERALL (averaged across 2 scenarios):
  Baseline:         1450.0 tokens/s
  Optimized:        1885.0 tokens/s
  Improvement:      +30.0%
==================================================

✓ TARGET MET: 2000.0 >= 2000 tokens/s
```

### Success Criteria
1. **Throughput**: Optimized ≥ 2000 tokens/s average
2. **Improvement**: Optimized shows 1.2x+ vs baseline
3. **Latency**: P95 latency improvement or stable
4. **Memory**: GPU memory usage within expected bounds

### Troubleshooting

#### Low Throughput
- Check GPU utilization with `nvidia-smi`
- Verify dynamic batching is enabled
- Increase `max_batch_size` or `target_batch_size`

#### High Latency
- Reduce `max_batch_size` to lower queuing delay
- Check if model fits in GPU memory
- Verify no CPU bottlenecks in tokenization

#### No Improvement
- Verify dynamic batching stats show actual batching
- Check workload has sufficient concurrency
- Review PrefillDecodeEngine configuration

## Advanced Usage

### Custom Scenarios
Edit `generate_workload()` in the benchmark script to create custom test patterns.

### Longer Generation
```bash
python scripts/benchmark_v030_endtoend.py \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --max-new-tokens 256
```

### Different Models
```bash
# Larger model
python scripts/benchmark_v030_endtoend.py \
    --model Qwen/Qwen2.5-7B-Instruct \
    --trust-remote-code

# Custom model
python scripts/benchmark_v030_endtoend.py \
    --model /path/to/custom/model
```

## Integration with CI/CD

### Regression Testing
Run benchmarks on each major release to detect performance regressions:

```bash
# Baseline
python scripts/benchmark_v030_endtoend.py \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --quick \
    --output baseline.json

# After changes
python scripts/benchmark_v030_endtoend.py \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --quick \
    --output current.json

# Compare
python -c "
import json
with open('baseline.json') as f1, open('current.json') as f2:
    b = json.load(f1)['summary']['overall']['avg_optimized_throughput']
    c = json.load(f2)['summary']['overall']['avg_optimized_throughput']
    print(f'Change: {(c/b-1)*100:+.1f}%')
"
```

### Continuous Monitoring
Set up weekly benchmarks to track performance trends over time.

## Next Steps

### Phase 2: Multi-GPU Validation
- Test distributed infrastructure with 2+ GPUs
- Validate tensor parallelism scaling
- Measure communication overhead

### Phase 3: Triton Kernel Integration
- Replace PyTorch kernels with Triton implementations
- Measure kernel-level performance gains
- Validate numerical accuracy

## Related Documentation

- [Dynamic Batching Guide](DYNAMIC_BATCHING.md)
- [Distributed Training](DISTRIBUTED.md)
- [Triton Kernels](TRITON_KERNELS.md)
- [v0.3.0 Progress Tracker](v0.3.0_PROGRESS.md)
