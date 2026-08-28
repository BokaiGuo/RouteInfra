# Mooncake 原生模块 - 与远程 KV 互补，性能最大化

## 性能测试结果（testdata_tiny.json + DeepSeek-R1-Distill-Qwen-7B）

| 配置 | tok/s | vs baseline |
|------|-------|-------------|
| baseline | 200.5 | +0% |
| fusion_infer (FIFO) | 270.0 | +34.7% |
| fusion_infer (length_asc) | 287.2 | +43.3% |
| **mooncake (RadixTree)** | **298.3** | **+48.8%** |
| mooncake + Paged KV | 296.6 | +47.9% |
| mooncake + prefix_chain | 297.5 | +48.4% |

## 互补设计总览

| 维度 | 远程 KV | Mooncake Native | 互补策略 |
|------|---------|-----------------|----------|
| **传输** | 跨节点 KV 传输（RDMA/TCP） | 单机内存 | 远程 fetch，Mooncake 本地回退 |
| **索引** | 全局 KV 索引（Redis） | 本地 RadixTree/Paged KV | match 取 max(matched_len)，双路 prefetch |
| **调度** | 无 | length_asc + prefix_chain | Mooncake 单机 KV-centric，减少 padding |
| **存储** | 分布式 block 池 | Paged block / InMemory | Hybrid: 远程优先，Mooncake 回退 + Put-back |

## 互补策略详解

### 1. 单机场景（无远程 KV）

```
Request → Mooncake(length_asc) → RadixTree match → prefetch → decode-only
```

- **length_asc**：短 prompt 优先，减少 batch 内 padding，提高 GPU 利用率
- **RadixTree**：共享 prefix 复用，decode-only 跳过 prefill
- **Paged KV**：可选，block 级管理，内存更可控

### 2. 多机场景（远程 KV + Mooncake）

```
Request → HybridKVStoreAdapter
  ├─ match: max(FlexKV.matched_len, Mooncake.matched_len)
  ├─ prefetch: FlexKV 远程 + Mooncake 本地并行
  ├─ get_past_key_values: FlexKV 优先，Mooncake 回退
  └─ put_back: FlexKV 返回的 KV → 写入 Mooncake 本地（下次同 prefix 本地命中）
```

- **Put-back 优化**：远程 KV 命中后，将 KV 写入 Mooncake 本地，后续相同 prefix 请求无需再走远程
- **双路 match**：远程未就绪时，Mooncake warmup 的 prefix 仍可 decode-only

### 3. 性能最大化要点

1. **Warmup 协同**：用高频 prefix 预热 Mooncake，远程 stub 或未命中时仍可加速
2. **Pin memory**：Mooncake 默认 `use_pin_memory_input=True`，加速 CPU→GPU
3. **Prefetch 并行**：Hybrid 下远程 prefetch 与本地 prefetch 可并行
4. **length_asc**：单机 batch 内按 prompt 长度升序，最小化 padding token

## 使用方式

```python
# 单机 Mooncake
config = EngineRunConfig(
    engine="mooncake",
    model_path="...",
    extra={"use_paged_kv": True},  # 可选 Paged KV
)
engine = MooncakeNativeEngine(config)

# 多机 Mooncake + 远程 KV
config = EngineRunConfig(
    engine="mooncake",
    model_path="...",
    extra={
        "remote_kv_endpoint": "127.0.0.1:30001",  # 或 flexkv_endpoint（兼容）
        "use_remote_kv_put_back": True,  # 远程命中后写入本地
    },
)
```
