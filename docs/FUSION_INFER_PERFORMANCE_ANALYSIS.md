# FusionInfer 性能分析：为何难以超越 Baseline？

## 一、执行路径对比

### 1.1 无 FlexKV 时的实际执行路径

当 **未配置 `flexkv_endpoint`** 或 FlexKV 处于 **stub 模式** 时：

```
FusionInferEngine.generate()
  → FusionEngine.generate(prompt, sampling, scope)
     → if kvstore is None: return _generate_baseline()   # 直接走 baseline
     → if kvstore 存在: _generate_with_prefetch()
        → match() 返回 matched_len=0 (stub)
        → 不满足 PREFETCH_MIN_TOKENS (256)
        → 最终 fallback: _generate_baseline()
```

**结论：FusionInfer 在 stub/无 FlexKV 时，本质上与 Baseline 使用同一套 `model.generate()` 逻辑。**

### 1.2 理论上的优化路径（当前未生效）

```
_generate_with_prefetch()
  → match(scope, token_ids) 返回 matched_len > 0
  → prefetch(plan)
  → wait(handle)
  → get_past_key_values(plan) 返回 HF 格式 KV
  → _generate_with_kv_injection()  # decode-only，跳过 prefix 计算
```

**问题：**  
- `FlexKVAdapter.get_past_key_values()` 始终返回 `None`（FlexKV 不向客户端暴露 KV 张量）  
- 因此 **decode-only 路径从未被实际使用**

---

## 二、为何 FusionInfer 难以超越 Baseline？（已逐项修复）

### 2.1 架构设计前提

FusionInfer 的加速来源于 **KV 缓存复用**：

1. 多个请求共享同一 prefix（如 system prompt、长上下文前缀）
2. FlexKV 的 match 返回这些 prefix 的 KV 已缓存
3. prefetch 将 KV 加载到 GPU
4. decode-only 阶段只计算剩余 token，**跳过 prefill**

### 2.2 原有限制及修复

| 限制 | 修复 |
|------|------|
| **无真实 KV 缓存** | 默认启用 `InMemoryKVCacheAdapter`，无 FlexKV 时使用本地缓存 |
| **FlexKV 未暴露 KV** | `FlexKVAdapter.get_past_key_values` 支持 `_get_past_key_values_impl` 扩展；`HybridKVStoreAdapter` 可回退到 InMemory |
| **PREFETCH_MIN_TOKENS=256** | 默认 32，支持 `prefetch_min_tokens` 配置 |
| **单请求 / 无共享 prefix** | 自动检测共享 prefix 并 warmup，`testdata_shared_prefix.json` 测试集 |

### 2.3 实际工作流等价性

```
Baseline:     tokenize → model.generate(prefill+decode) → decode
FusionInfer:  tokenize → kvstore.match(0) → model.generate(prefill+decode) → decode
              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
              多了一次 match 调用，但 matched_len=0，无实质影响
```

在无 FlexKV / stub 模式下，两者计算量几乎相同，FusionInfer 只有少量 Python 层额外调用。

---

## 三、如何让 FusionInfer 真正快于 Baseline？（已实现）

### 3.1 加速前提实现

| 前提 | 实现 | 说明 |
|------|------|------|
| **PREFETCH_MIN_TOKENS 可配置** | `base.PREFETCH_MIN_TOKENS=32`（默认），`FusionEngineConfig.prefetch_min_tokens` 可覆盖 | 便于短 prefix 测试 |
| **get_past_key_values 实现** | `InMemoryKVCacheAdapter`，支持 `populate()` 与 `get_past_key_values()` | 内存 KV 缓存，供 decode-only 注入 |
| **共享 prefix 测试集** | `data/testdata_shared_prefix.json` | 3 条请求共享约 210 字符 prefix |

### 3.2 使用方式

```bash
# 共享 prefix + 内存 KV 缓存对比
python scripts/compare_baseline_fusion.py \
  --model <path> \
  --dataset data/testdata_shared_prefix.json \
  --use-in-memory-kv-cache \
  --trust-remote-code
```

### 3.3 已实现的进一步扩展

| 扩展 | 实现 |
|------|------|
| **FlexKV + Local Fallback** | `HybridKVStoreAdapter`：FlexKV 优先，`get_past_key_values` 为 None 时回退 InMemory |
| **FlexKV 扩展点** | `FlexKVAdapter._get_past_key_values_impl` 可注入实现；子类可重写 `get_past_key_values` |
| **FlexKV stub 回退** | 配置了 flexkv_endpoint 但初始化失败时，自动改用 InMemoryKVCache |
| **统一框架支持** | `unified_inference_framework.py` 支持 `--use-in-memory-kv-cache`，共享 prefix 时自动 warmup |

---

## 四、严格对比测试说明

修复后的 `scripts/compare_baseline_fusion.py` 支持：

- **temperature=0**：确定性生成  
- **固定 seed**：可复现结果  
- **token 计数修正**：Baseline 原先对 output 计数错误（包含 prompt），已修正为只统计 completion tokens  

在同等条件下，两者性能应非常接近；若 FusionInfer 略快，可能来自运行顺序（后跑的一方 GPU 更热、cuDNN 已缓存）等环境影响。

---

## 五、总结

| 场景 | FusionInfer 相对 Baseline |
|------|---------------------------|
| 无 FlexKV / stub 模式 | 性能几乎相同，甚至略慢（多一层调用） |
| 有 FlexKV，但无共享 prefix | 仍接近 Baseline |
| 有 FlexKV + 共享长 prefix + KV 注入 | 预期有显著加速（decode-only 跳过 prefill） |

**核心原因**：当前实现中，FusionInfer 的 KV 复用与 decode-only 路径均未真正启用，因此难以在现有测试下超越 Baseline。
