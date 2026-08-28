# 性能优化模块（参考 VLLM/SGLang/LightLLM）

## 整合后的单一最优配置

所有优化已合并为 **FusionInfer** 默认配置，无需额外参数：

| 模块 | 说明 |
|------|------|
| length_asc 调度 | 按 prompt 长度升序，减少 padding |
| InMemory KV Cache | 共享 prefix 复用，decode-only 加速 |
| Prefetch | CPU/GPU 重叠，异步准备下一批 |
| 多线程 Tokenization | tokenize_max_workers=2，充分利用 CPU |
| pin_memory + non_blocking | 传输优化 |
| runtime_tuning | TF32、matmul precision |
| **异构计算** | `core/heterogeneous`：可配置 prefetch_depth、HeterogeneousConfig |

**使用**：`engine="fusion_infer"`，无需配置 extra。增强异构：`extra["heterogeneous_prefetch_depth"]=2`。

---

## 已实现并验证有效的模块（历史参考）

### 1. 运行时调优（core/inference/runtime_tuning）

参考 vLLM/LightLLM 的 CUDA 后端优化。

- **TF32**：Ampere+ GPU 上加速 float32 matmul，精度影响极小
- **float32_matmul_precision**：high，平衡精度与速度
- 在引擎 `setup()` 时自动调用，可通过 `extra["disable_runtime_tuning"]=True` 关闭

### 2. 异步传输（non_blocking）

参考 SGLang/vLLM 的 CPU-GPU 传输重叠。

- 所有 `inputs.to(device)` 改为 `inputs.to(device, non_blocking=True)`
- 使 CPU→GPU 传输与计算重叠，减少阻塞
- 已接入：baseline.py、fusion_infer/engine/core.py

### 3. 输入准备（core/inference/input_preparation）

参考 vLLM 的 pin_memory 预取。

- **prepare_inputs_for_device**：CPU 张量先 pin_memory 再 non_blocking to(device)，加速 DMA 传输
- 支持 BatchEncoding、dict、Tensor
- 实测 **+15.4% tok/s**（testdata_tiny + DeepSeek-R1-Distill-Qwen-7B）

**配置**：默认启用；`extra["use_pin_memory_input"]=False` 可关闭

### 4. 请求调度（core/scheduling）

参考 LightLLM SJF、SGLang LPM、vLLM 长度分组。

| 策略 | 说明 | 实测效果 |
|------|------|----------|
| **fifo** | 保持原序 | 基线 |
| **length_asc** | 按 prompt 长度升序，相似长度 batch 减少 padding | **+37% tok/s** ✓ |
| **length_desc** | 按 prompt 长度降序 | - |
| **sjf** | 短作业优先（按 output_len），利于减少尾延迟 | ✓ |
| **lpm** | 最长前缀优先，共享 prefix 利于 KV cache 命中 | - |
| **prefix_chain** | SGLang RadixAttention 风格，贪心链式排列使相邻请求共享最长前缀 | **+20% tok/s** ✓ |

**配置**：`extra["schedule_policy"] = "length_asc"`（默认）

### 5. 多线程 Tokenization（fusion_infer/prefetch/tokenize_parallel）

参考 P0 异构计算，充分利用 CPU 多核。

- **batch_tokenize_parallel**：将 prompts 分块，每块在子线程中 tokenize，主线程合并并 pad
- 实测 **+40% tok/s**（testdata_tiny + DeepSeek-R1-Distill-Qwen-7B, batch_size=4）

**配置**：`extra["tokenize_max_workers"] = 2` 或 4

### 6. 异步批量预取（core/inference/batch_prefetch）

参考 SGLang Zero-Overhead Scheduling。

- 在 GPU 执行当前 batch 时，CPU 异步准备下一 batch（tokenize + to_device）
- 实现 CPU/GPU 重叠，减少空转
- 实测 **+20% tok/s**（testdata_tiny + DeepSeek-R1-Distill-Qwen-7B, batch_size=2）

**配置**：`extra["use_async_prefetch"] = True`，需 `batch_size > 1`

### 7. InMemory KV Cache

参考 SGLang RadixAttention、vLLM PagedAttention 的 KV 复用思路。

- 共享 prefix 请求复用 prefill 结果，走 decode-only 路径
- 实测 **+16.2% tok/s**（共享 prefix 数据集）

**配置**：`extra["use_in_memory_kv_cache"] = True`（默认）

### 8. 组合效果

length_asc + InMemory KV Cache：**+16.3% tok/s**

---

## 未保留的模块

| 模块 | 原因 |
|------|------|
| **torch.compile reduce-overhead** | 与 Transformers `generate` 动态 shape 不兼容，触发 CUDAGraphs 错误 |
| **chunked prefill** | 需大改 generate 流程，当前测试数据 prompt 较短，收益有限 |

---

## 性能测试

```bash
# 优化模块基准测试（model_path、testdata_tiny）
python scripts/benchmark_optimizations.py \
  --model model_path/DeepSeek-R1-Distill-Qwen-7B \
  --dataset data/testdata_tiny.json \
  --num-samples 10 \
  --framework baseline \
  --batch-size 2 \
  --trust-remote-code \
  --output report.json
```

测试配置包括：
- 基线（fifo）
- prefix_chain（SGLang RadixAttention 风格）
- length_asc
- use_async_prefetch（SGLang Zero-Overhead 风格）
- length_asc + InMemory KV Cache

---

## CLI 参数

- `--schedule-policy fifo|sjf|lpm|length_asc|length_desc`（unified 框架）
- `--use-in-memory-kv-cache` / `--no-use-in-memory-kv-cache`
