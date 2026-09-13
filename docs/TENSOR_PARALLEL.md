# Tensor Parallelism Implementation

## Overview

Tensor Parallelism (TP) is a model parallelism technique that splits individual layers across multiple GPUs, enabling larger models and higher throughput. This document describes RouteInfra's TP implementation for v0.3.0 Phase 2.

## Architecture

### Core Concepts

**Tensor Parallelism** splits weight matrices across GPUs:
- Each GPU holds a shard of the weights
- Forward pass requires communication between GPUs
- Backward pass (if needed) also requires synchronization

**Column Parallelism**: Split weight matrix by columns (output features)
- Used for: MLP up-projection, QKV projection in attention
- Communication: All-Reduce after computation

**Row Parallelism**: Split weight matrix by rows (input features)  
- Used for: MLP down-projection, attention output projection
- Communication: All-Gather before computation

### Design Goals

1. **Minimal Code Changes**: Integrate with existing FusionInfer engine
2. **Automatic Sharding**: Transparent weight distribution across GPUs
3. **Efficient Communication**: Use NCCL for fast GPU-GPU transfers
4. **Flexible Configuration**: Support 2, 4, 8 GPU setups
5. **Backward Compatible**: Works with existing single-GPU code

## Implementation Plan

### Week 5: Core Infrastructure

**Goal**: Build basic TP primitives and communication layer

**Tasks**:
1. Create `routeinfra/native/distributed/` module
   - `process_group.py` - Process group management using torch.distributed
   - `communication.py` - All-reduce, all-gather, broadcast primitives
   - `tensor_parallel.py` - TP context and utilities

2. Create parallel linear layers
   - `ColumnParallelLinear` - Column-wise sharded linear layer
   - `RowParallelLinear` - Row-wise sharded linear layer
   - Both should support bias, initialization, and dtype conversion

3. Add initialization and cleanup
   - `init_distributed()` - Initialize process group
   - `get_tensor_parallel_group()` - Get TP process group
   - `get_tensor_parallel_rank()` - Get rank within TP group
   - `get_tensor_parallel_world_size()` - Get TP world size

**Files to Create**:
```
routeinfra/native/distributed/
├── __init__.py
├── process_group.py
├── communication.py
├── tensor_parallel.py
└── parallel_layers.py
```

**Test Files**:
```
tests/unit/native/distributed/
├── test_process_group.py
├── test_communication.py
└── test_parallel_layers.py
```

### Week 6: Model Integration

**Goal**: Integrate TP into transformer layers

**Tasks**:
1. Create model patcher for automatic TP conversion
   - Detect Linear layers in attention and MLP
   - Replace with ColumnParallel/RowParallel equivalents
   - Handle QKV projection splitting

2. Modify attention mechanism
   - Split num_heads across GPUs
   - Each GPU computes attention for its head subset
   - No communication needed during attention computation

3. Modify MLP layers
   - Up-projection: ColumnParallel
   - Down-projection: RowParallel
   - All-Reduce after down-projection

4. Weight loading and sharding
   - Load full weights on rank 0
   - Shard and distribute to other ranks
   - Or load sharded checkpoints directly

**Files to Modify**:
- `routeinfra/fusion_infer/engine/core.py` - Add TP initialization
- `routeinfra/native/attention/model_patcher.py` - Add TP patching

**Files to Create**:
- `routeinfra/native/distributed/model_parallel.py` - Model conversion utilities

### Week 7: Testing and Optimization

**Goal**: Validate correctness and optimize performance

**Tasks**:
1. Multi-GPU testing
   - 2-GPU correctness tests
   - 4-GPU correctness tests
   - 8-GPU correctness tests
   - Compare outputs with single-GPU baseline

2. Performance benchmarking
   - Measure throughput scaling (2x, 4x, 8x)
   - Measure communication overhead
   - Profile GPU utilization
   - Optimize bottlenecks

3. Integration with dynamic batching
   - Ensure TP works with dynamic batch sizes
   - Test batch size adjustments across GPUs

4. Documentation and examples
   - Usage guide with examples
   - Performance tuning guide
   - Troubleshooting guide

## Technical Details

### Communication Patterns

**ColumnParallel Linear**:
```python
# Input: [batch, seq_len, hidden_size]
# Weight: [hidden_size, output_size // tp_world_size]
# Output: [batch, seq_len, output_size // tp_world_size]
#
# No input communication needed
# Output is kept sharded OR all-reduced if needed
```

**RowParallel Linear**:
```python
# Input: [batch, seq_len, hidden_size // tp_world_size]  
# Weight: [hidden_size // tp_world_size, output_size]
# Output: [batch, seq_len, output_size]
#
# All-reduce output across TP group
```

### Attention Splitting

For multi-head attention with `num_heads` heads:
- Each GPU handles `num_heads // tp_world_size` heads
- QKV projection: ColumnParallel (splits heads)
- Attention computation: No communication
- Output projection: RowParallel (all-reduces result)

### MLP Splitting

For MLP with hidden size expansion:
```
x -> up_proj -> activation -> down_proj -> output
```

- `up_proj`: ColumnParallel (no communication)
- Activation: Local computation
- `down_proj`: RowParallel (all-reduces output)

### Initialization

```python
import torch.distributed as dist
from routeinfra.native.distributed import init_distributed

# Initialize on each GPU
init_distributed(
    backend="nccl",
    init_method="env://",  # Or "tcp://..."
    world_size=4,          # Total number of GPUs
    rank=gpu_id            # This GPU's ID
)
```

### Usage Example

```python
from routeinfra.native.distributed import get_tensor_parallel_world_size
from routeinfra.fusion_infer.engine.core import FusionEngineConfig, FusionEngine

# Initialize distributed (do this once per process)
init_distributed(backend="nccl")

# Create engine with TP enabled
config = FusionEngineConfig(
    model_id="Qwen/Qwen2.5-7B-Instruct",
    tensor_parallel_size=4,  # Use 4 GPUs
)

engine = FusionEngine(config)

# Generate (same API as before)
result = engine.generate("Hello, world!", max_new_tokens=128)
print(result.text)
```

## Expected Performance

### Throughput Scaling

**Ideal scaling** (with perfect parallelism):
- 2-GPU: 2x throughput
- 4-GPU: 4x throughput  
- 8-GPU: 8x throughput

**Realistic scaling** (accounting for communication overhead):
- 2-GPU: 1.8-1.9x throughput (~90-95% efficiency)
- 4-GPU: 3.4-3.6x throughput (~85-90% efficiency)
- 8-GPU: 6.4-7.2x throughput (~80-90% efficiency)

### Target Metrics (from v0.3.0 roadmap)

Based on v0.2.0 baseline of 1800-2160 tokens/s:
- **2-GPU**: 3200-4000 tokens/s
- **4-GPU**: 6000-7500 tokens/s  
- **8-GPU**: 11000-15000 tokens/s

## Limitations

### Current Implementation Limitations

1. **Homogeneous GPUs**: All GPUs must have same memory and compute capability
2. **Static TP Size**: Cannot change TP size after initialization
3. **Single Node**: Multi-node TP not supported in v0.3.0
4. **NCCL Only**: Requires NVIDIA GPUs with NCCL support
5. **No Pipeline Parallelism**: Only TP, no PP (pipeline parallelism)

### Future Enhancements (v0.4.0+)

1. **Multi-Node TP**: Scale across multiple nodes
2. **Hybrid Parallelism**: Combine TP + PP + DP
3. **Heterogeneous GPUs**: Support mixed GPU types
4. **Dynamic TP**: Change TP size at runtime
5. **ZeRO Integration**: Combine with ZeRO optimizer states

## Testing Strategy

### Unit Tests (15 planned)

1. Process group initialization and cleanup
2. All-reduce correctness
3. All-gather correctness
4. Broadcast correctness
5. ColumnParallelLinear correctness
6. RowParallelLinear correctness
7. ColumnParallel + RowParallel composition
8. Attention splitting correctness
9. MLP splitting correctness
10. Weight sharding and loading
11. Multi-GPU gradient flow (if training)
12. 2-GPU end-to-end
13. 4-GPU end-to-end
14. 8-GPU end-to-end
15. TP + dynamic batching integration

### Integration Tests

- Full model inference with TP
- Compare TP outputs with single-GPU baseline
- Measure throughput scaling
- Measure memory usage per GPU
- Stress test with large batch sizes

### Benchmark Tests

- Throughput vs TP size (1, 2, 4, 8 GPUs)
- Latency vs TP size
- Communication overhead measurement
- GPU utilization measurement

## Related Documentation

- [Dynamic Batching](DYNAMIC_BATCHING.md)
- [v0.3.0 Progress Tracker](v0.3.0_PROGRESS.md)
- [Architecture Overview](ARCHITECTURE.md)
