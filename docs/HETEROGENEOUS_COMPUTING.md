# 异构计算模块

实现 CPU 与 GPU 的流水线重叠，充分利用异构硬件，减少空转。

## 已接入引擎

FusionInfer 引擎已接入以下异构能力：
- `heterogeneous_prefetch_depth > 1` 时使用 `create_heterogeneous_prefetch_iterator`（多批预取）
- `create_batch_prefetch_iterator` 传入 `max_workers`（预取线程数）
- `setup()` 中调用 `apply_heterogeneous_runtime_tuning`
- `cpu_offload_gb > 0` 时启用模型层 CPU offload

## 技术栈

| 技术 | 说明 | 配置 |
|------|------|------|
| **多线程 Tokenization** | CPU 多核并行 tokenize | `tokenize_max_workers` |
| **异步预取** | GPU 计算时 CPU 准备下一批 | `heterogeneous_prefetch_depth` |
| **Pin Memory** | 加速 CPU→GPU DMA | `use_pin_memory_input` |
| **Non-blocking 传输** | 传输与计算重叠 | `use_non_blocking_transfer` |
| **TF32 / matmul** | GPU 后端调优 | `runtime_tuning` |
| **CPU 模型层 offload** | 显存不足时部分层放 CPU | `cpu_offload_gb` |

## 流水线阶段

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│ Stage 1     │     │ Stage 2     │     │ Stage 3     │
│ CPU         │ ──► │ CPU→GPU     │ ──► │ GPU         │
│ Tokenization│     │ Transfer     │     │ Forward     │
└─────────────┘     └─────────────┘     └─────────────┘
       │                   │                   │
       │   batch N+1       │   batch N+1       │   batch N
       └───────────────────┴───────────────────┘
                    重叠：GPU 算 N 时，CPU 准备 N+1
```

## 配置方式

### extra 参数

```python
config = EngineRunConfig(
    engine="fusion_infer",
    model_path="...",
    cpu_offload_gb=4,  # 显存不足时 offload 到 CPU（GiB）
    extra={
        "tokenize_max_workers": 2,       # CPU tokenize 线程数
        "heterogeneous_prefetch_depth": 2,  # 预取深度（1=单批 ahead，2=两批）
        "use_pin_memory_input": True,
        "use_non_blocking_transfer": True,
        "apply_heterogeneous_runtime_tuning": True,  # setup 时调用
    },
)
```

### HeterogeneousConfig

```python
from routeinfra.core.heterogeneous import HeterogeneousConfig, get_default_heterogeneous_config

cfg = HeterogeneousConfig(
    tokenize_max_workers=2,
    prefetch_depth=2,
    use_pin_memory=True,
    use_non_blocking_transfer=True,
)
# 转为 extra
extra = cfg.to_extra_dict()
```

## 预取深度

- **prefetch_depth=1**（默认）：仅准备下一批，与原 `create_batch_prefetch_iterator` 等价
- **prefetch_depth=2**：提前准备两批，适合 tokenize 较慢或 batch 较小
- **prefetch_depth=3,4**：更高重叠，需更多 CPU 线程

## 模块结构

```
routeinfra/core/heterogeneous/
├── __init__.py      # 对外接口
├── config.py        # HeterogeneousConfig
├── pipeline.py      # create_heterogeneous_prefetch_iterator
└── runtime.py       # apply_heterogeneous_runtime_tuning
```

## 参考

- SGLang Zero-Overhead Scheduling
- vLLM CPU-GPU 传输重叠
- LightLLM 多线程 tokenization
