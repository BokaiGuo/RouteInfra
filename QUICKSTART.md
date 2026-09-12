# RouteInfra 快速开始

## 5 分钟上手

### 1. 安装

```bash
git clone https://github.com/your-repo/routeinfra.git
cd routeinfra
pip install -e .
```

**可选：启用 FlashAttention-2 以获得更好的性能** (推荐):

```bash
pip install flash-attn --no-build-isolation
```

或使用预构建版本：

```bash
pip install -e ".[flash-attn]"
```

> **注意**: FlashAttention-2 需要 CUDA 11.6+ 和兼容的 GPU。如果安装失败，FusionInfer 会自动回退到 SDPA。

### 2. 运行第一个推理

```bash
routeinfra-infer \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --framework fusion_infer \
  --input-len 64 \
  --output-len 32
```

**预期输出**:
```
Inference complete
  throughput_req_per_s: 2.16
  tokens_per_second: 206.94
  elapsed_time_s: 1.392
```

### 3. 运行 Benchmark

```bash
python /tmp/benchmark_standard.py
```

### 4. 查看测试

```bash
pytest tests/ -v
```

**结果**: 165 passed ✅

---

## 核心概念

### 证据驱动路由

```python
from routeinfra.evidence import route_request, SLOConstraints

# 基于 SLO 约束路由
plan = route_request(
    model="qwen2.5-7b",
    constraints=SLOConstraints(
        max_cost=0.01,
        max_ttft_ms=100,
    ),
)

# plan 包含: model, engine, device, receipt
print(f"Routed to: {plan.engine} on {plan.device}")
```

### 跨引擎执行

```python
# RouteInfra 可以路由到多个引擎
engines = ["vllm", "sglang", "ollama", "fusion_infer"]

for engine in engines:
    result = infer(model="qwen2.5-1.5b", engine=engine)
    print(f"{engine}: {result.tokens_per_second} tokens/s")
```

---

## 文档导航

- **README.md**: 项目介绍
- **COMPARISON.md**: 与 vLLM/SGLang/Mooncake 对比
- **BENCHMARK.md**: 性能基准测试
- **PROJECT_SUMMARY.md**: 项目完成总结
- **docs/EXTERNAL_ENGINE_INTEGRATION.md**: 外部引擎集成

---

## 常见问题

**Q: RouteInfra 是 vLLM 的替代品吗？**

A: 不是。RouteInfra 是路由层，可以路由到 vLLM、SGLang 等引擎。

**Q: 性能如何？**

A: FusionInfer 约为 vLLM 的 13-20%。性能优化在路线图中。

**Q: 何时使用 RouteInfra？**

A: 当你需要：
- 跨引擎路由
- 证据驱动选择
- 失败透明
- 多引擎环境

---

**更多**: 见 [README.md](README.md)
