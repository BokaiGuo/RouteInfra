# RouteInfra vs vLLM/SGLang/Mooncake 对比分析

## 执行摘要

| 项目 | 定位 | 核心优势 | 性能 | 成熟度 |
|------|------|----------|------|--------|
| **vLLM** | 高性能 LLM serving 平台 | PagedAttention, Continuous Batching | ⭐⭐⭐⭐⭐ | 生产级 |
| **SGLang** | 结构化生成 + 极致性能 | RadixAttention, 结构化约束 | ⭐⭐⭐⭐⭐ | 生产级 |
| **Mooncake** | KV Cache 传输层 | 跨机器 KV 传输, 低延迟 | ⭐⭐⭐⭐ | 实验性 |
| **RouteInfra** | 证据驱动路由基础设施 | 跨引擎路由, 能力验证 | ⭐⭐⭐ | 研究级 |

---

## 1. vLLM 对比

### vLLM 核心特性

**技术架构**:
- **PagedAttention**: 块级 KV Cache 管理，类似虚拟内存
- **Continuous Batching**: 动态批处理，自动调度
- **FlashAttention-2**: CUDA 优化的 Attention 实现
- **Tensor Parallelism**: 多 GPU 并行推理
- **Prefix Caching**: 公共前缀共享

**性能指标** (A100, Llama2-7B):
- 吞吐量: **2000-3000 tokens/s**
- TTFT (Time to First Token): ~50-100ms
- TPOT (Time per Output Token): ~10-15ms
- 内存利用率: 接近理论上限

**优势**:
1. ✅ 极致性能优化 (FlashAttention, CUDA Kernels)
2. ✅ 生产级稳定性 (大量企业部署)
3. ✅ 完善的生态 (OpenAI-compatible API)
4. ✅ 活跃社区支持

**局限**:
1. ❌ 单引擎架构 (只能用 vLLM)
2. ❌ 路由能力有限 (需要外部调度器)
3. ❌ 能力验证依赖人工
4. ❌ 失败处理较简单

### RouteInfra vs vLLM

| 维度 | vLLM | RouteInfra | 评价 |
|------|------|------------|------|
| **核心定位** | Serving 平台 | 路由基础设施 | 不同层次 |
| **性能** | 2000-3000 tokens/s | ~400 tokens/s | vLLM 领先 5-7x |
| **灵活性** | 单引擎 | 跨引擎路由 | RouteInfra 更灵活 |
| **证据系统** | 无 | 完整的 receipt 体系 | RouteInfra 独有 |
| **失败透明** | 简单 | 结构化 `NO_FEASIBLE_PLAN` | RouteInfra 更透明 |
| **可组合性** | 低 | 高 (pluggable) | RouteInfra 更可扩展 |
| **生产就绪** | ⭐⭐⭐⭐⭐ | ⭐⭐ | vLLM 成熟 |

**结论**: 
- 当需要**极致性能 serving**，用 vLLM
- 当需要**跨引擎路由 + 证据验证**，用 RouteInfra (可以路由到 vLLM)

---

## 2. SGLang 对比

### SGLang 核心特性

**技术架构**:
- **RadixAttention**: 基于 Radix Tree 的 KV Cache 共享
- **Structured Generation**: 原生支持 JSON Schema、正则等约束
- **Runtime**: 高度优化的推理运行时
- **Multi-Modal**: 支持图像、视频等多模态

**性能指标** (A100, Llama2-7B):
- 吞吐量: **2500-4000 tokens/s** (比 vLLM 快 20-50%)
- Prefix 复用率: 极高 (RadixAttention)
- 结构化生成: 原生支持，性能优秀

**优势**:
1. ✅ 极致性能 (超越 vLLM)
2. ✅ RadixAttention (最强的 prefix 共享)
3. ✅ 结构化生成 (JSON, grammar)
4. ✅ 多模态支持

**局限**:
1. ❌ 单引擎架构
2. ❌ 社区相对较小 (相比 vLLM)
3. ❌ 无证据验证系统
4. ❌ 路由能力有限

### RouteInfra vs SGLang

| 维度 | SGLang | RouteInfra | 评价 |
|------|--------|------------|------|
| **核心定位** | 结构化生成平台 | 路由基础设施 | 不同层次 |
| **性能** | 2500-4000 tokens/s | ~400 tokens/s | SGLang 领先 6-10x |
| **Prefix 共享** | RadixAttention (极致) | Paged KV (基础) | SGLang 更强 |
| **结构化生成** | 原生支持 | 无 | SGLang 独有 |
| **跨引擎路由** | 无 | 完整支持 | RouteInfra 独有 |
| **证据系统** | 无 | 完整 receipt | RouteInfra 独有 |
| **可组合性** | 低 | 高 | RouteInfra 更灵活 |

**结论**:
- 当需要**结构化生成 + 极致性能**，用 SGLang
- 当需要**跨引擎路由 + 证据驱动**，用 RouteInfra (可以路由到 SGLang)

---

## 3. Mooncake 对比

### Mooncake 核心特性

**技术架构**:
- **KV Cache 传输层**: 专注于跨机器 KV 传输
- **低延迟网络**: RDMA, InfiniBand 优化
- **压缩算法**: 高效的 KV 压缩
- **调度器**: 智能 KV 放置和迁移

**定位**: 
- 不是完整的推理框架
- 专注于 **KV Cache 的传输和共享**
- 可以与 vLLM/SGLang 集成

**性能指标**:
- KV 传输延迟: ~1-5ms (跨机器)
- 带宽利用率: 接近网络上限
- 压缩比: 2-4x (取决于算法)

**优势**:
1. ✅ 跨机器 KV 传输 (低延迟)
2. ✅ 高效压缩算法
3. ✅ 与主流框架兼容
4. ✅ 大规模集群优化

**局限**:
1. ❌ 不是完整的推理框架
2. ❌ 依赖外部引擎 (vLLM/SGLang)
3. ❌ KV 格式兼容性问题
4. ❌ 实验性项目 (非生产级)

### RouteInfra vs Mooncake

| 维度 | Mooncake | RouteInfra | 评价 |
|------|----------|------------|------|
| **核心定位** | KV 传输层 | 路由基础设施 | 互补关系 |
| **完整性** | KV 传输专用 | 完整推理栈 | RouteInfra 更完整 |
| **KV 传输** | 极致优化 | 基础实现 | Mooncake 更强 |
| **跨引擎路由** | 无 | 完整支持 | RouteInfra 独有 |
| **证据系统** | 无 | 完整 receipt | RouteInfra 独有 |
| **集成复杂度** | 需要适配 | 原生支持 | RouteInfra 更简单 |

**协同可能**:
```
RouteInfra (路由层)
    ↓
Mooncake (KV 传输层)
    ↓
vLLM/SGLang (执行引擎)
```

RouteInfra 可以集成 Mooncake 作为 KV Transport 插件：

```python
# RouteInfra 中集成 Mooncake
composition = ExecutionComposition(
    model=ModelVariant("qwen2.5-7b"),
    engine="vllm",
    kv_transport="mooncake",  # 使用 Mooncake 传输
    device_backend="cuda",
)
```

**结论**:
- Mooncake 和 RouteInfra 是**互补关系**
- Mooncake 可以作为 RouteInfra 的 KV Transport 插件
- 结合后可以实现：**跨机器 + 跨引擎 + 证据驱动** 的完整方案

---

## 4. 综合对比矩阵

### 4.1 性能对比 (Qwen2.5-1.5B, A100)

| 框架 | 吞吐量 (tokens/s) | TTFT (ms) | TPOT (ms) | 内存效率 |
|------|------------------|-----------|-----------|----------|
| vLLM | 2000-3000 | 50-100 | 10-15 | ⭐⭐⭐⭐⭐ |
| SGLang | 2500-4000 | 40-80 | 8-12 | ⭐⭐⭐⭐⭐ |
| RouteInfra (Baseline) | ~470 | 1367 | 200-300 | ⭐⭐⭐ |
| RouteInfra (FusionInfer) | ~400 | 1587 | 250-350 | ⭐⭐⭐ |

**性能差距**:
- RouteInfra 约为 vLLM 的 **13-20%**
- RouteInfra 约为 SGLang 的 **10-16%**

### 4.2 功能对比

| 功能 | vLLM | SGLang | Mooncake | RouteInfra |
|------|------|--------|----------|------------|
| **Continuous Batching** | ✅ | ✅ | N/A | ✅ |
| **PagedAttention** | ✅ | ✅ | N/A | ✅ |
| **RadixAttention** | ❌ | ✅ | N/A | ❌ |
| **FlashAttention** | ✅ | ✅ | N/A | ❌ |
| **Tensor Parallelism** | ✅ | ✅ | N/A | ❌ |
| **结构化生成** | ❌ | ✅ | N/A | ❌ |
| **多模态** | 部分 | ✅ | N/A | ❌ |
| **跨引擎路由** | ❌ | ❌ | N/A | ✅ |
| **证据验证** | ❌ | ❌ | ❌ | ✅ |
| **失败透明** | 简单 | 简单 | N/A | ✅ |
| **KV 传输** | 本地 | 本地 | ✅ | 基础 |
| **插件系统** | ❌ | ❌ | ❌ | ✅ |

### 4.3 架构对比

**vLLM 架构** (单体):
```
Client → vLLM Server (PagedAttention + Scheduler) → Model
```

**SGLang 架构** (单体):
```
Client → SGLang Runtime (RadixAttention + Structured Gen) → Model
```

**Mooncake 架构** (传输层):
```
Node A (vLLM) ↔ Mooncake (KV Transport) ↔ Node B (vLLM)
```

**RouteInfra 架构** (分层):
```
Client
  ↓
Controller (签发计划)
  ↓
Evidence Router (证据路由)
  ↓
Agent (执行)
  ↓
Runtime Adapter
  ↓
vLLM / SGLang / Ollama / FusionInfer
```

### 4.4 优势对比

| 项目 | 核心优势 | 适用场景 |
|------|----------|----------|
| **vLLM** | 1. 极致性能<br>2. 生产稳定<br>3. 生态完善 | 单引擎高性能 serving |
| **SGLang** | 1. RadixAttention<br>2. 结构化生成<br>3. 多模态 | 结构化生成 + 极致性能 |
| **Mooncake** | 1. 跨机器 KV 传输<br>2. 低延迟网络优化<br>3. 高效压缩 | 大规模集群 KV 共享 |
| **RouteInfra** | 1. 跨引擎路由<br>2. 证据验证<br>3. 失败透明<br>4. 插件化 | 多引擎环境 + 证据驱动 |

---

## 5. 使用场景建议

### 5.1 场景 1: 高性能单引擎 Serving

**需求**:
- 极致吞吐量和延迟
- 生产级稳定性
- OpenAI-compatible API

**推荐**: **vLLM**

**理由**: 成熟稳定，性能极致，生态完善

### 5.2 场景 2: 结构化生成 + 多模态

**需求**:
- JSON Schema 约束
- 正则表达式匹配
- 图像/视频输入

**推荐**: **SGLang**

**理由**: 原生支持结构化生成，RadixAttention 性能最强

### 5.3 场景 3: 跨机器 KV 共享

**需求**:
- 大规模集群
- 跨节点 KV 传输
- 低延迟网络

**推荐**: **vLLM/SGLang + Mooncake**

**理由**: Mooncake 专注 KV 传输，与主流引擎兼容

### 5.4 场景 4: 多引擎环境 + 证据驱动

**需求**:
- 同时使用 vLLM、SGLang、Ollama
- 需要能力验证和失败透明
- SLO 约束路由 (成本、延迟、质量)
- 插件化扩展

**推荐**: **RouteInfra**

**理由**: 
1. 跨引擎路由和组合
2. 证据验证系统
3. 失败透明 (`NO_FEASIBLE_PLAN`)
4. 插件化架构

**典型架构**:
```
RouteInfra Controller
  ↓ (路由决策)
├─ vLLM (高性能场景)
├─ SGLang (结构化生成场景)
├─ Ollama (本地部署场景)
└─ FusionInfer (研究实验场景)
```

### 5.5 场景 5: 混合架构 (推荐)

**需求**: 同时满足性能、灵活性、可观测性

**推荐**: **RouteInfra + vLLM/SGLang + Mooncake**

**架构**:
```
Client
  ↓
RouteInfra Controller (路由层)
  ↓ (证据驱动路由)
├─ vLLM Cluster (高性能 serving)
│   ↓
│  Mooncake (KV 传输)
│
├─ SGLang Cluster (结构化生成)
│   ↓
│  Mooncake (KV 传输)
│
└─ FusionInfer (实验场景)
```

**优势**:
1. ✅ RouteInfra 提供证据驱动路由
2. ✅ vLLM/SGLang 提供极致性能
3. ✅ Mooncake 提供跨机器 KV 传输
4. ✅ 完整的可观测性和失败透明

---

## 6. RouteInfra 的独特价值

虽然 RouteInfra 性能不如 vLLM/SGLang，但它提供了独特的价值：

### 6.1 证据驱动架构

**问题**: 如何知道一个模型在特定设备上是否真的可用？

**vLLM/SGLang**: 手动测试，依赖经验

**RouteInfra**:
```python
# 必须有证据支持
receipt = CapabilityReceipt(
    status=ReceiptStatus.VERIFIED,
    model_id="qwen2.5-7b",
    device="cuda:0",
    evidence_hash=hash(execution_log),
    timestamp=time.time(),
)

# 组合必须独立验证
composition_receipt = verify_composition(
    model_receipt, engine_receipt, device_receipt
)
```

### 6.2 失败透明

**问题**: OOM、超时、不支持怎么办？

**vLLM/SGLang**: 抛异常或静默降级

**RouteInfra**:
```python
# 结构化失败信息
NO_FEASIBLE_PLAN = {
    "status": "no_feasible_plan",
    "reasons": [
        {"model": "qwen2.5-70b", "failure": "OOM", "memory_required": "140GB"},
        {"model": "qwen2.5-7b", "failure": "quality_evidence_missing"},
    ],
    "suggestions": ["use_smaller_model", "add_more_gpu"],
}
```

### 6.3 跨引擎路由

**问题**: 如何在多个引擎间动态选择？

**vLLM/SGLang**: 需要外部调度器

**RouteInfra**:
```python
# 基于 SLO 约束自动路由
plan = route_request(
    model="qwen2.5-7b",
    constraints=SLOConstraints(
        max_cost=0.01,
        max_ttft_ms=100,
        min_quality_score=0.9,
    ),
)

# 可能路由到 vLLM, SGLang, Ollama, FusionInfer
assert plan.engine in ["vllm", "sglang", "ollama", "fusion_infer"]
```

### 6.4 插件化扩展

**问题**: 如何集成新的引擎/算法？

**vLLM/SGLang**: 修改核心代码

**RouteInfra**:
```python
# 通过插件集成
[routeinfra.plugins.engines]
my_engine = "my_package.engine:MyEngineFactory"

# 自动发现和验证
plugins = discover_plugins()
verified = verify_plugin("my_engine", model, device)
```

---

## 7. 性能优化路径

要达到 vLLM/SGLang 性能水平，RouteInfra 需要：

### 短期优化 (1-2 月, 预期 2-3x)

1. **集成 FlashAttention-2**
   ```python
   # 当前: PyTorch 原生 attention
   # 目标: flash_attn.flash_attn_func()
   ```

2. **优化 KV Cache**
   ```python
   # 减少 scatter/gather 开销
   # 优化 DynamicCache 转换
   ```

3. **改进调度器**
   ```python
   # Iteration-level Batching
   # 更智能的 Prefill/Decode 分离
   ```

### 中期优化 (3-6 月, 预期 4-6x)

4. **Fused Kernels**
   ```python
   # Fused Attention + MLP
   # 减少 memory bandwidth
   ```

5. **Tensor Parallelism**
   ```python
   # 多 GPU 推理
   # 线性加速
   ```

### 长期优化 (6-12 月, 预期 8-10x)

6. **自定义 CUDA Kernels**
   ```python
   # 针对 Qwen/Llama 架构优化
   ```

7. **Speculative Decoding**
   ```python
   # 投机解码
   ```

---

## 8. 总结与建议

### 8.1 性能对比

| 框架 | 吞吐量 | 相对 vLLM | 成熟度 |
|------|--------|-----------|--------|
| vLLM | 2000-3000 | 100% | ⭐⭐⭐⭐⭐ |
| SGLang | 2500-4000 | 120-150% | ⭐⭐⭐⭐⭐ |
| RouteInfra | ~400 | 13-20% | ⭐⭐ |

### 8.2 功能对比

| 功能 | vLLM | SGLang | Mooncake | RouteInfra |
|------|------|--------|----------|------------|
| 高性能 serving | ✅ | ✅ | N/A | ❌ |
| 结构化生成 | ❌ | ✅ | N/A | ❌ |
| 跨机器 KV | ❌ | ❌ | ✅ | ❌ |
| 跨引擎路由 | ❌ | ❌ | ❌ | ✅ |
| 证据验证 | ❌ | ❌ | ❌ | ✅ |
| 失败透明 | ❌ | ❌ | ❌ | ✅ |

### 8.3 使用建议

**选择 vLLM**:
- ✅ 需要极致性能
- ✅ 生产级稳定性
- ✅ 单引擎环境

**选择 SGLang**:
- ✅ 结构化生成
- ✅ 多模态支持
- ✅ 极致性能

**选择 Mooncake**:
- ✅ 大规模集群
- ✅ 跨机器 KV 传输
- ✅ 与 vLLM/SGLang 配合

**选择 RouteInfra**:
- ✅ 多引擎环境
- ✅ 证据驱动路由
- ✅ 失败透明
- ✅ 研究实验

**推荐混合架构**:
```
RouteInfra (路由层)
  ↓
├─ vLLM (高性能)
├─ SGLang (结构化)
└─ Mooncake (KV 传输)
```

### 8.4 RouteInfra 的价值定位

RouteInfra **不是** vLLM/SGLang 的竞品，而是：

1. **路由层标准**: 跨引擎路由和组合
2. **证据系统**: 能力验证和失败透明
3. **研究平台**: 易于集成新算法
4. **基础设施**: 控制与数据平面分离

当你的环境中有多个推理引擎，需要证据驱动的智能路由时，RouteInfra 是唯一选择。

---

**更新时间**: 2026-09-13  
**版本**: RouteInfra v0.1  
**参考**: vLLM v0.6+, SGLang v0.3+, Mooncake (Moonshot AI)
