# RouteInfra Performance Benchmark

> Historical notes only. The numbers below do not have a shared, verified evidence
> manifest and must not be used for release claims or cross-engine ranking. See
> [the experiment evidence protocol](docs/DECISION_EVOLUTION.md).

## Quick Start

```bash
# Run standard benchmark
python /tmp/benchmark_standard.py

# Results saved to: /tmp/routeinfra_standard_benchmark.json
```

## Historical Results (Qwen2.5-1.5B)

### Throughput Comparison

| Scenario | Baseline | FusionInfer | Ratio |
|----------|----------|-------------|-------|
| chat_short | 173.5 | 150.9 | 87% |
| rag_retrieval | 1290.4 | 1078.6 | 84% |
| code_gen | 247.0 | 217.2 | 88% |
| burst | 170.8 | 147.5 | 86% |
| **Average** | **470.4** | **398.6** | **85%** |

### Key Metrics

- **Baseline**: HuggingFace native implementation
- **FusionInfer**: RouteInfra's experimental engine with Paged KV Cache
- **Performance**: FusionInfer achieves ~85% of baseline throughput
- **Features**: FusionInfer adds KV reuse, continuous batching, and cross-engine routing

## Comparison with Production Frameworks

| Framework | Throughput (tokens/s) | Optimization Level |
|-----------|----------------------|-------------------|
| vLLM | 2000-3000 | Production (FlashAttention-2, CUDA kernels) |
| SGLang | 2500-4000 | Production (RadixAttention, highly optimized) |
| RouteInfra (Baseline) | ~470 | Research (PyTorch native) |
| RouteInfra (FusionInfer) | ~400 | Research (Paged KV, early stage) |

**Current Gap**: RouteInfra is at ~13-20% of vLLM performance

## Why RouteInfra?

RouteInfra is **not** trying to replace vLLM/SGLang. Instead, it provides:

1. **Evidence-Driven Routing**: Verified capability receipts, not claims
2. **Cross-Engine Composition**: Route across vLLM, SGLang, Ollama, TRT-LLM
3. **Pluggable Architecture**: Easy integration of new engines and algorithms
4. **Control/Data Plane Separation**: Controller signs plans, agents execute directly

## Optimization Roadmap

### Phase 1: Near-term (2-3x improvement)
- [ ] Integrate FlashAttention-2
- [ ] Optimize KV Cache scatter/gather
- [ ] Improve scheduler (iteration-level batching)

### Phase 2: Mid-term (4-6x improvement)
- [ ] Fused kernels (Attention + MLP)
- [ ] Tensor Parallelism support
- [ ] Better memory layout

### Phase 3: Long-term (8-10x improvement)
- [ ] Custom CUDA kernels
- [ ] Speculative Decoding
- [ ] Advanced KV compression

## Full Report

See [/tmp/routeinfra_performance_report.md](/tmp/routeinfra_performance_report.md) for detailed analysis.
