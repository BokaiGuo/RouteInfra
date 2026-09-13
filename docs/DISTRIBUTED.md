# Distributed Multi-GPU Inference

This guide covers RouteInfra's distributed inference capabilities using Tensor Parallelism.

## Overview

RouteInfra supports efficient multi-GPU inference through Tensor Parallelism (TP), which splits model weights across multiple GPUs to enable serving large models that don't fit on a single GPU.

### Key Features

- **Tensor Parallelism**: Split model layers across multiple GPUs
- **Column/Row Parallel Linear Layers**: Efficient sharded matrix multiplication
- **Communication Primitives**: Optimized all-reduce, all-gather, broadcast operations
- **Zero-overhead Single-GPU Mode**: No performance penalty when running on single GPU

## Architecture

### Process Groups

Process groups manage distributed communication between GPUs:

```python
from routeinfra.native.distributed import (
    init_distributed,
    get_world_size,
    get_rank,
)

# Initialize distributed environment
init_distributed(backend="nccl")  # Use NCCL for GPU communication

world_size = get_world_size()  # Total number of GPUs
rank = get_rank()  # Current GPU rank (0 to world_size-1)
```

### Tensor Parallelism

Tensor Parallelism splits model weights across GPUs:

```python
from routeinfra.native.distributed import init_tensor_parallel

# Initialize TP with 4-way parallelism
init_tensor_parallel(tp_size=4)
```

## Parallel Linear Layers

### ColumnParallelLinear

Splits output features across GPUs. No communication on forward pass.

```python
from routeinfra.native.distributed import ColumnParallelLinear

# Create column-parallel layer
layer = ColumnParallelLinear(
    in_features=4096,
    out_features=11008,  # Each GPU gets 11008/4 = 2752 features
    bias=True,
    gather_output=False,  # Keep output sharded
)

# Input: [batch, seq, 4096]
# Output per GPU: [batch, seq, 2752]
output = layer(input)
```

**When to use:**
- First layer of MLP (projects to larger hidden dimension)
- Attention query/key/value projections
- Any layer where output stays sharded for next layer

### RowParallelLinear

Splits input features across GPUs. All-reduce on forward pass.

```python
from routeinfra.native.distributed import RowParallelLinear

# Create row-parallel layer
layer = RowParallelLinear(
    in_features=11008,  # Each GPU gets 11008/4 = 2752 features
    out_features=4096,
    bias=True,
    input_is_parallel=True,  # Input already sharded
)

# Input per GPU: [batch, seq, 2752]
# Output (after all-reduce): [batch, seq, 4096]
output = layer(input)
```

**When to use:**
- Final layer of MLP (projects back to model dimension)
- Attention output projection
- Any layer where input is sharded but output needs full tensor

## Communication Primitives

### All-Reduce

Sum tensors across all GPUs:

```python
from routeinfra.native.distributed import all_reduce
import torch.distributed as dist

tensor = torch.randn(1024, device="cuda")
all_reduce(tensor, op=dist.ReduceOp.SUM)  # In-place operation
```

### All-Gather

Gather tensors from all GPUs:

```python
from routeinfra.native.distributed import all_gather

tensor = torch.randn(256, device="cuda")
tensor_list, _ = all_gather(tensor)
# tensor_list contains tensors from all GPUs
```

### Broadcast

Send tensor from source GPU to all others:

```python
from routeinfra.native.distributed import broadcast

tensor = torch.randn(1024, device="cuda")
broadcast(tensor, src=0)  # Rank 0 sends to all
```

## Converting Models to Tensor Parallel

### From Standard PyTorch Model

```python
import torch.nn as nn
from routeinfra.native.distributed import (
    ColumnParallelLinear,
    RowParallelLinear,
)

# Original model
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.up_proj = nn.Linear(4096, 11008)
        self.down_proj = nn.Linear(11008, 4096)
    
    def forward(self, x):
        return self.down_proj(self.up_proj(x))

# Convert to tensor parallel
class TPMLP(nn.Module):
    def __init__(self, mlp: MLP):
        super().__init__()
        # Up projection: column parallel (output sharded)
        self.up_proj = ColumnParallelLinear.from_linear(
            mlp.up_proj,
            gather_output=False,
        )
        # Down projection: row parallel (input sharded, output gathered)
        self.down_proj = RowParallelLinear.from_linear(
            mlp.down_proj,
            input_is_parallel=True,
        )
    
    def forward(self, x):
        # x: [batch, seq, 4096] (replicated on all GPUs)
        # hidden: [batch, seq, 11008/tp_size] (sharded)
        # output: [batch, seq, 4096] (gathered)
        hidden = self.up_proj(x)
        output = self.down_proj(hidden)
        return output
```

### Attention Layer

```python
class TPAttention(nn.Module):
    def __init__(self, attention):
        super().__init__()
        # QKV projections: column parallel
        self.qkv_proj = ColumnParallelLinear.from_linear(
            attention.qkv_proj,
            gather_output=False,
        )
        # Output projection: row parallel
        self.o_proj = RowParallelLinear.from_linear(
            attention.o_proj,
            input_is_parallel=True,
        )
        
        self.num_heads = attention.num_heads
        self.head_dim = attention.head_dim
    
    def forward(self, x):
        batch, seq, dim = x.shape
        
        # QKV projection (sharded across heads)
        qkv = self.qkv_proj(x)
        # qkv: [batch, seq, 3 * num_heads * head_dim / tp_size]
        
        # Split into Q, K, V and reshape
        # ... attention computation on sharded heads ...
        
        # Output projection (gathers across heads)
        output = self.o_proj(attn_output)
        return output
```

## Running with Multiple GPUs

### Using torchrun

```bash
# Run with 4 GPUs
torchrun --nproc_per_node=4 your_script.py

# Run with 8 GPUs across 2 nodes
torchrun \
    --nproc_per_node=4 \
    --nnodes=2 \
    --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    your_script.py
```

### Initialization Script

```python
import torch
from routeinfra.native.distributed import (
    init_distributed,
    init_tensor_parallel,
    get_rank,
)

def main():
    # Initialize distributed backend
    init_distributed(backend="nccl")
    
    # Initialize tensor parallelism (uses all GPUs by default)
    init_tensor_parallel()
    
    rank = get_rank()
    print(f"[Rank {rank}] Initialized")
    
    # Load model and convert to TP
    model = load_model()
    model = convert_to_tensor_parallel(model)
    model = model.cuda()
    
    # Run inference
    inputs = get_inputs()
    outputs = model(inputs)
    
    print(f"[Rank {rank}] Done")

if __name__ == "__main__":
    main()
```

## Performance Considerations

### Communication Overhead

- **ColumnParallel**: No communication on forward pass (output stays sharded)
- **RowParallel**: One all-reduce per forward pass
- Minimize all-reduce calls by keeping intermediate activations sharded

### Memory Distribution

With 4-way TP on a 70B parameter model:
- Each GPU holds ~17.5B parameters
- Activations are either replicated (input) or sharded (intermediate)
- KV cache can be sharded across TP group

### Optimal Patterns

1. **MLP Block**:
   - `ColumnParallel` (up projection) → `RowParallel` (down projection)
   - Single all-reduce at the end

2. **Attention Block**:
   - `ColumnParallel` (QKV projection) → attention → `RowParallel` (output)
   - Single all-reduce at the end

3. **Full Transformer Layer**:
   ```
   Input (replicated)
     ↓
   Attention (Column → Row)  ← 1 all-reduce
     ↓
   MLP (Column → Row)        ← 1 all-reduce
     ↓
   Output (replicated)
   
   Total: 2 all-reduces per layer
   ```

## Testing

### Single-GPU Tests

```bash
# Run tests without actual distributed setup
pytest tests/unit/native/distributed/ -v
```

### Multi-GPU Tests

```bash
# Run with 2 GPUs (requires actual hardware)
torchrun --nproc_per_node=2 -m pytest \
    tests/unit/native/distributed/test_communication.py::TestCommunicationMultiGPU \
    -v
```

## Debugging

### Check Distributed State

```python
from routeinfra.native.distributed import (
    is_distributed_initialized,
    get_world_size,
    get_rank,
    get_tensor_parallel_world_size,
)

print(f"Distributed: {is_distributed_initialized()}")
print(f"World size: {get_world_size()}")
print(f"Rank: {get_rank()}")
print(f"TP size: {get_tensor_parallel_world_size()}")
```

### Verify Weight Sharding

```python
# Check that weights are actually sharded
layer = ColumnParallelLinear(4096, 11008)
expected_shard_size = 11008 // get_tensor_parallel_world_size()

print(f"Weight shape: {layer.weight.shape}")
print(f"Expected: (4096, {expected_shard_size})")
```

### Common Issues

1. **Size not divisible by TP size**:
   ```
   ValueError: out_features (11000) must be divisible by tp_world_size (4)
   ```
   Solution: Ensure all dimensions are divisible by your TP size

2. **Mismatched tensor shapes**:
   - Check that `input_is_parallel` flag matches actual input state
   - Verify `gather_output` is set correctly for consumer layers

3. **NCCL errors**:
   - Ensure all GPUs are visible: `CUDA_VISIBLE_DEVICES=0,1,2,3`
   - Check network connectivity between nodes

## See Also

- [Dynamic Batching](DYNAMIC_BATCHING.md) - Efficient request batching
- [KV Cache Optimization](KV_CACHE.md) - Memory-efficient KV cache management
- [Triton Kernels](TRITON_KERNELS.md) - Custom GPU kernels for fusion
