# Triton Kernels for RouteInfra

**Status**: Foundation Complete (v0.3.0 Phase 1 - Week 1)  
**Date**: September 13, 2026  
**Implementation**: `routeinfra/native/kernels/`

---

## Executive Summary

This document describes the **custom Triton kernel infrastructure** implemented in RouteInfra v0.3.0 to enable high-performance GPU operations for inference workloads.

### Key Components

1. **Triton KV Gather Kernel** - Custom CUDA kernel for paged KV cache operations
2. **PyTorch Fallbacks** - Compatible fallback implementations for all platforms
3. **Automatic Dispatch** - Runtime selection of optimal backend
4. **Comprehensive Testing** - 9 tests validating correctness and compatibility

### Current Status

- ✅ Triton infrastructure complete with automatic fallback
- ✅ KV gather kernel numerically correct vs PyTorch baseline
- ✅ All 227 tests passing (including 9 new Triton tests)
- ⚠️ Performance optimization pending (current kernel is 0.7x PyTorch speed)

---

## Architecture

### Module Structure

```
routeinfra/native/kernels/
├── __init__.py          # Automatic backend selection
├── triton_ops.py        # Triton CUDA kernels
└── fallback.py          # PyTorch fallback implementations
```

### Automatic Backend Selection

```python
from routeinfra.native.kernels import fused_kv_gather

# Automatically uses Triton if available, PyTorch fallback otherwise
past = fused_kv_gather(
    k_cache=k_cache,
    v_cache=v_cache,
    block_ids=[0, 1, 2],
    num_tokens=48,
    batch_size=1,
    num_layers=32,
    num_kv_heads=12,
    head_size=128,
    block_size=16,
)
```

**Selection Logic**:
1. Check if Triton is installed and CUDA is available
2. If yes: use `fused_kv_gather_triton()`
3. If no: fall back to `fused_kv_gather_pytorch()`
4. Guaranteed numerical compatibility

---

## Implementation Details

### Triton KV Gather Kernel

**Purpose**: Fuse block gathering, reshape, permute, and batch expansion into a single GPU kernel.

**Current Implementation** (`triton_ops.py`):

```python
@triton.jit
def _fused_kv_gather_kernel(
    k_cache_ptr, v_cache_ptr, block_ids_ptr,
    k_out_ptr, v_out_ptr,
    num_blocks_to_gather, block_size, num_heads, head_dim, num_tokens,
    # ... strides
):
    """
    Simplified kernel: one program per (head, token) pair.
    
    Grid: (num_heads, num_tokens)
    
    Each program:
    1. Calculates which cache block contains its token
    2. Loads block_id from block_ids array
    3. Gathers K and V values for that (head, token)
    4. Stores to output in permuted layout
    """
    head_idx = tl.program_id(0)
    token_idx = tl.program_id(1)
    
    # Calculate block location
    block_idx_in_list = token_idx // block_size
    offset_in_block = token_idx % block_size
    
    # Load block ID
    block_id = tl.load(block_ids_ptr + block_idx_in_list)
    
    # Gather from cache
    k_base_ptr = (k_cache_ptr + 
                  block_id * k_cache_stride_block +
                  offset_in_block * k_cache_stride_token +
                  head_idx * k_cache_stride_head)
    
    # Load head_dim values in vectorized chunks
    dims = tl.arange(0, BLOCK_SIZE_HEAD_DIM)
    k_vals = tl.load(k_base_ptr + dims * k_cache_stride_dim, mask=dims < head_dim)
    
    # Store to output
    k_out_offset = (head_idx * out_stride_head +
                    token_idx * out_stride_token +
                    dims * out_stride_dim)
    tl.store(k_out_ptr + k_out_offset, k_vals, mask=dims < head_dim)
```

**Grid Configuration**:
- Grid: `(num_heads, num_tokens)`
- Each program processes one (head, token) pair
- Vectorized loads across `head_dim` dimension

**Why Simple Grid?**
- First implementation prioritizes correctness and compatibility
- Avoids complex control flow (Triton doesn't support `break`)
- Easy to verify against PyTorch baseline
- Foundation for future optimization

---

## Performance Analysis

### Current Benchmark Results

**Test Configuration**:
- Model: Qwen2.5-1.5B dimensions (32 layers, 12 heads, 128 head_dim)
- Workload: 512 tokens across 32 blocks
- Device: NVIDIA A100 40GB
- Measurement: 20 iterations with warmup

**Results** (Week 2 Final):
```
PyTorch: 0.56ms per call
Triton:  0.79ms per call
Speedup: 0.71x (slower)
```

### Why Is It Slower?

1. **PyTorch is Already Highly Optimized**: 
   - v0.2.0 fused_ops.py uses optimized torch.cat and tensor operations
   - Benefits from PyTorch's kernel fusion and memory optimizations
   - CUDA-level optimizations in gather and permute operations

2. **Fine-Grained Grid**: One program per (head, token) creates overhead
   - 12 heads × 512 tokens = 6,144 programs launched
   - Each program only loads 128 values (head_dim)
   - Launch overhead dominates for small workloads

3. **No Shared Memory**: Block metadata loaded repeatedly
   - Each program loads same `block_id` value
   - Could be cached but benefit is minimal

4. **Tiled Grid Attempts Failed**:
   - Tested TILE_SIZE=32 (reduced programs 32x)
   - Memory access patterns became non-coalesced
   - Control flow overhead in kernel dominated
   - Result: 0.64-0.71x slower than PyTorch

### Week 2 Optimization Attempts

**Strategies Tested**:
1. ✅ Tiled grid with TILE_SIZE=32 → 0.64x speedup (worse)
2. ✅ Vectorized dimension loads with power-of-2 blocks → 0.71x speedup
3. ✅ Block-level memory coalescing → 0.68x speedup
4. ✅ Simplified kernel with optimal vectorization → 0.71x speedup

**Conclusion**: 
For this specific operation (gather + reshape + permute), PyTorch's implementation is already optimal. Triton kernels excel at fusion but cannot beat specialized gather/permute ops.

### Future Opportunities

**Where Triton Will Excel**:
1. **Fused Attention Kernels** (Phase 2-3): Combining gather + attention will show clear wins
2. **Multi-GPU Communication**: Custom kernels for all-reduce/all-gather
3. **Speculative Decoding**: Fused draft + verification kernels

**Current Decision**: 
Keep PyTorch as default. Triton infrastructure is ready for future fusion opportunities where benefits are clearer.

---

## PyTorch Fallback

**Implementation** (`fallback.py`):

```python
def fused_kv_gather_pytorch(
    k_cache, v_cache, block_ids, num_tokens, batch_size,
    num_layers, num_kv_heads, head_size, block_size,
):
    """
    PyTorch-based fused KV gather (v0.2.0 implementation).
    
    Serves as:
    1. Fallback when Triton unavailable
    2. CPU-compatible alternative
    3. Reference implementation for correctness
    """
    device = k_cache.device
    
    # Handle empty edge case
    if not block_ids or num_tokens == 0:
        return [empty_tensors(batch_size, num_kv_heads, 0, head_size) 
                for _ in range(num_layers)]
    
    bid_t = torch.tensor(block_ids, device=device, dtype=torch.long)
    
    past = []
    for layer_idx in range(num_layers):
        # Gather blocks
        k_blocks = k_cache[layer_idx][bid_t]
        v_blocks = v_cache[layer_idx][bid_t]
        
        # Reshape and slice
        k_flat = k_blocks.reshape(-1, num_kv_heads, head_size)[:num_tokens]
        v_flat = v_blocks.reshape(-1, num_kv_heads, head_size)[:num_tokens]
        
        # Fused permute + unsqueeze + expand
        k_out = k_flat.permute(1, 0, 2).unsqueeze(0)
        v_out = v_flat.permute(1, 0, 2).unsqueeze(0)
        
        if batch_size > 1:
            k_out = k_out.expand(batch_size, -1, -1, -1)
            v_out = v_out.expand(batch_size, -1, -1, -1)
        
        past.append((k_out, v_out))
    
    return past
```

**Benefits**:
- Works on CPU, CUDA, ROCm, MPS
- Matches v0.2.0 performance
- No dependencies beyond PyTorch
- Proven correctness (218 tests passing)

---

## Testing

### Test Suite (`tests/test_triton_kernels.py`)

**9 Comprehensive Tests**:

1. `test_triton_availability` - Detect Triton installation
2. `test_fused_kv_gather_correctness_small` - Numerical correctness vs PyTorch
3. `test_fused_kv_gather_batch_expansion` - Batch size > 1 handling
4. `test_fused_kv_gather_single_token` - Edge case: 1 token
5. `test_fused_kv_gather_automatic_dispatch` - Backend selection works
6. `test_triton_performance_vs_pytorch` - Performance benchmark (informational)
7. `test_fallback_when_triton_unavailable` - PyTorch fallback works
8. `test_empty_block_ids` - Edge case: empty input
9. `test_cross_layer_consistency` - Multi-layer output shapes

**All 9 tests passing** ✅

### Correctness Validation

**Method**: Compare Triton vs PyTorch outputs element-wise

```python
# Generate same inputs
k_cache = torch.randn(2, 8, 16, 4, 64, device='cuda', dtype=torch.float16)
v_cache = torch.randn(2, 8, 16, 4, 64, device='cuda', dtype=torch.float16)

# Run both implementations
past_pytorch = fused_kv_gather_pytorch(k_cache, v_cache, ...)
past_triton = fused_kv_gather_triton(k_cache, v_cache, ...)

# Verify match
for layer_idx in range(num_layers):
    k_pytorch, v_pytorch = past_pytorch[layer_idx]
    k_triton, v_triton = past_triton[layer_idx]
    
    assert torch.allclose(k_pytorch, k_triton, rtol=1e-3, atol=1e-3)
    assert torch.allclose(v_pytorch, v_triton, rtol=1e-3, atol=1e-3)
```

**Result**: All values match within FP16 tolerance (1e-3) ✅

---

## Usage Guide

### Installation

**Required** (already in project):
```bash
pip install torch>=2.0.0
```

**Optional** (for Triton kernels):
```bash
pip install triton>=2.1.0
```

### Basic Usage

```python
from routeinfra.native.kernels import fused_kv_gather, TRITON_AVAILABLE

# Check backend
print(f"Triton available: {TRITON_AVAILABLE}")

# Use with automatic dispatch
past_kv = fused_kv_gather(
    k_cache=k_cache,  # [num_layers, num_blocks, block_size, num_heads, head_dim]
    v_cache=v_cache,
    block_ids=[0, 1, 3, 5],  # Which blocks to gather
    num_tokens=64,            # Total tokens to extract
    batch_size=1,
    num_layers=32,
    num_kv_heads=12,
    head_size=128,
    block_size=16,
)

# Returns: List[(k, v)] per layer
# k, v shape: [batch_size, num_heads, num_tokens, head_dim]
```

### Force Specific Backend

```python
from routeinfra.native.kernels import (
    fused_kv_gather_triton,
    fused_kv_gather_pytorch,
)

# Force Triton (will error if unavailable)
past_triton = fused_kv_gather_triton(...)

# Force PyTorch (always works)
past_pytorch = fused_kv_gather_pytorch(...)
```

---

## Integration with BlockManager

The Triton kernels are **not yet integrated** into the main inference pipeline. Current status:

**v0.2.0 Status**:
- `block_manager.py` uses `fused_ops.py` (PyTorch-only)
- Performance: 6.8ms gather, 4.1ms scatter per step

**v0.3.0 Integration Plan**:
```python
# routeinfra/native/paged_kv/block_manager.py

from routeinfra.native.kernels import fused_kv_gather, TRITON_AVAILABLE

class BlockManager:
    def blocks_to_past_key_values(self, request_id: str, batch_size: int = 1):
        # Replace fused_ops.fused_gather_kv with kernels.fused_kv_gather
        past = fused_kv_gather(
            k_cache=self._k_cache,
            v_cache=self._v_cache,
            block_ids=self._request_blocks[request_id],
            num_tokens=self._get_seq_len(request_id),
            batch_size=batch_size,
            num_layers=self.allocator.num_layers,
            num_kv_heads=self.allocator.num_kv_heads,
            head_size=self.allocator.head_size,
            block_size=self.allocator.block_size,
        )
        # ... convert to DynamicCache
```

**When to Integrate**:
- After Triton kernel optimization (Phase 1)
- When Triton version achieves >= 1.2x speedup vs PyTorch
- Not yet - current kernel is slower

---

## Future Work

### Short Term (v0.3.0 Phase 1)

1. **Triton Optimization - COMPLETE** ✅
   - Tested multiple optimization strategies (tiled grid, vectorization, coalescing)
   - Result: PyTorch implementation is already optimal for this operation
   - Decision: Keep PyTorch as default, focus on higher-impact optimizations

2. **Iteration-Level Batching** (Week 3 - NEW PRIORITY)
   - Enhance prefill_decode.py with dynamic batch adjustment
   - Target: 1.2-1.4x GPU utilization improvement
   - Higher impact than micro-optimizing KV operations

3. **FlashAttention-2 Integration** (Week 3-4 - Alternative Path)
   - Simple config change: `attn_implementation="flash_attention_2"`
   - Expected: 1.3-1.5x speedup
   - Easier win than custom Triton kernels

### Medium Term (v0.3.0 Phase 2-3)

4. **Fused Attention Kernel** (Week 5-6)
   - Implement FlashAttention-style kernel in Triton
   - Fuse gather + attention into single kernel
   - Target: 2-3x speedup for full decode step
   - **This is where Triton will excel** - fusion opportunities

5. **Multi-GPU Support** (Week 5-7)
   - Extend kernels for Tensor Parallelism
   - Add all-reduce/all-gather communication
   - Split computation across GPUs

### Long Term (v0.4.0+)

6. **Speculative Decoding Kernels**
   - Fused draft token generation
   - Parallel verification kernel

7. **Prefix Caching Kernels**
   - Copy-on-write block management
   - Fast prefix matching

---

## Troubleshooting

### Triton Not Available

**Symptom**: `TRITON_AVAILABLE = False`

**Solution**: Install Triton
```bash
pip install triton>=2.1.0
```

**Note**: PyTorch fallback works on all platforms without Triton

### Numerical Mismatch

**Symptom**: Triton and PyTorch outputs don't match

**Debug**:
```python
# Check tolerance
torch.allclose(k_pytorch, k_triton, rtol=1e-3, atol=1e-3)

# Check exact difference
diff = (k_pytorch - k_triton).abs()
print(f"Max diff: {diff.max()}, Mean diff: {diff.mean()}")
```

**Expected**: Max diff < 1e-3 for FP16, < 1e-5 for FP32

### Performance Regression

**Symptom**: Triton slower than expected

**Check**:
1. Grid size: `print(grid)` before kernel launch
2. Block size: Ensure `BLOCK_SIZE_HEAD_DIM` is power of 2
3. Warmup: Run 5-10 iterations before timing
4. Synchronization: Call `torch.cuda.synchronize()` before/after timing

---

## References

### Academic Papers

- **Triton**: Easy Data-Parallel Programming for Neural Network Applications
- **FlashAttention**: Fast and Memory-Efficient Exact Attention
- **PagedAttention**: Efficient Memory Management for LLM Inference

### Implementation References

- **Triton Tutorial**: https://triton-lang.org/main/getting-started/tutorials/
- **FlashAttention-2**: https://github.com/Dao-AILab/flash-attention
- **vLLM Kernels**: https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/layers

---

## Appendix: Design Decisions

### Why Triton Over Pure CUDA?

**Pros**:
- Higher-level programming model (easier to write/maintain)
- Automatic memory management
- Better portability across GPU architectures
- Active community and ecosystem

**Cons**:
- Some overhead vs hand-optimized CUDA
- Limited control flow support
- Newer, less mature than CUDA

**Decision**: Use Triton for initial implementation, optimize hot paths with CUDA if needed

### Why Keep PyTorch Fallback?

**Reasons**:
1. **Compatibility**: Works on CPU, Apple Silicon, AMD GPUs
2. **Simplicity**: Single dependency (PyTorch)
3. **Correctness**: Proven implementation (218 tests)
4. **Performance**: Already optimized (v0.2.0 fused ops)

**Strategy**: PyTorch is default until Triton proves faster

---

**Document Version**: 1.1  
**Last Updated**: September 13, 2026 (Week 2 Complete)  
**Status**: Foundation Complete, PyTorch Default  
**Next Step**: Iteration-level batching (v0.3.0 Week 3) - Higher ROI than kernel micro-optimization
