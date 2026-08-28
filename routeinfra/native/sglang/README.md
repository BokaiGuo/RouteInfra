# SGLang 原生模块 - 与 vLLM 互补，性能最大化

## 性能测试结果（testdata_tiny.json + DeepSeek-R1-Distill-Qwen-7B）

| 配置 | tok/s | vs baseline |
|------|-------|-------------|
| baseline | 213.4 | +0% |
| sglang (prefix_chain) | 267.7 | +25.4% |
| vllm_style (length_asc) | 291.2 | +36.5% |
| native_vllm (length_asc) | 286.2 | +34.1% |
| **native_vllm + Paged KV** | **296.3** | **+38.9%** |
| SGLang + length_asc_prefix_chain | 292.4 | +37.0% |
| vLLM + prefix_chain | 295.2 | +38.3% |

互补结论：length_asc（vLLM）在本数据集更优；混合策略 length_asc_prefix_chain / vLLM+prefix_chain 接近最佳；共享 prefix 多的数据集 SGLang 路径可进一步拉开差距。

## 互补设计总览

| 维度 | SGLang | vLLM | 互补策略 |
|------|--------|------|----------|
| **Prefix 匹配** | Token 级 RadixTree，partial 可复用 | Block 级 hash，exact match | SGLang 多轮/分支；vLLM 模板 batch |
| **调度** | prefix_chain 链式排列 | length_asc 长度升序 | 按 workload 选择或 length_asc_prefix_chain |
| **存储** | RadixTree token→KV | Paged block 池 | 可组合：RadixTree 映射 prefix→blocks |
| **适用场景** | 多轮对话、RAG、树状推理 | 高吞吐、长度差异大 | 混合策略自动切换 |

## 互补策略

### 1. 共享 prefix 多（SGLang 路径）
```
Request → sglang(prefix_chain) → RadixTree match → decode-only
```

### 2. 长度差异大（vLLM 路径）
```
Request → vllm(length_asc) → batch 相似长度 → 减少 padding
```

### 3. 混合（length_asc_prefix_chain）
```
Request → 先 length_asc 分组 → 组内 prefix_chain → 兼顾 padding 与 prefix 复用
```

## 使用方式

```python
# SGLang 原生
config = EngineRunConfig(
    engine="sglang",
    model_path="...",
)
engine = SGLangNativeEngine(config)

# vLLM 风格（互补）
config = EngineRunConfig(
    engine="vllm_style",  # 或 native_vllm
    model_path="...",
)
engine = engine_cls(config)  # VLLMStyleEngine

# 混合调度
config = EngineRunConfig(
    engine="sglang",
    model_path="...",
    extra={"schedule_policy": "length_asc_prefix_chain"},
)
```
