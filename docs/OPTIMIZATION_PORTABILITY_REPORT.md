# 推理优化可移植性调研报告

基于 VLLM、SGLang、LightLLM 的 GitHub/文档提取，面向 Transformers + 简单 KV 缓存项目的可移植优化模块分析。

---

## 1. Continuous Batching（请求级动态批处理）

### 核心思路

- **静态批处理**：同一 batch 内所有请求必须全部生成结束才返回。
- **Continuous Batching**：每步（每个 token 或每轮）结束后，将已完成的序列从 batch 中移除，并立刻把新请求加入，实现“滚动批处理”，减少 GPU 空闲时间，并降低首 token 延迟。

**VLLM 实现要点**：
- `Scheduler` 每轮决定是执行 prefill 还是 decode。
- `BlockManager` 按序列管理 KV 块，序列完成后立即释放块。
- 按 `max_num_batched_tokens` 和 `max_num_seqs` 做 token/序列数预算。
- 异步 API 端通过 `AsyncLLMEngine` 自然支持，离线 `LLM.generate()` 目前仍为静态 batch。

**SGLang / LightLLM**：
- Router 决定当前轮为 prefill 还是 decode，并选择请求。
- 多进程协作：Router 调度、ModelBackend 执行。
- 每轮结束后，已完成的请求离开 batch，新请求进入。

### 实现要点（可移植到本项目）

| 组件 | 说明 |
|------|------|
| 请求队列 | 异步接收请求，维护 `pending` 队列 |
| 调度器 | 每步选择：prefill 请求集合 + decode 请求集合，满足 token 预算 |
| KV 块管理 | 序列级 KV 分配与回收（与 block 或 paged KV 对应） |
| 推理循环 | 替换 `model.generate()`，改为手动 `model.forward()` 循环 + 自定义 batch 构造 |
| 输出回调 | 序列完成时立刻回调/流式输出 |

### 在本项目中的可行性与难度

| 维度 | 评估 |
|------|------|
| 可行性 | 中等；需改推理主循环，但架构允许 |
| 实现难度 | **高** |
| 主要障碍 | 当前依赖 `model.generate()`，需改为单步 forward 循环；需引入调度器和请求队列；`FusionEngine.generate_batch` 为同步静态 batch |

**建议落地路径**：
1. 先实现手动 decode 循环（已有 `_generate_with_kv_injection` 为参考）。
2. 再实现 request queue + 简单 scheduler（prefill/decode 分离选择）。
3. 最后引入 paged KV 或序列级 KV 管理，支持多请求并发与释放。

---

## 2. Chunked Prefill（长 prompt 分块 prefill）

### 核心思路

- **一次性 prefill**：长 prompt 一次性送入，注意力激活内存为 O(batch × seq_len × hidden_dim)，易 OOM。
- **Chunked Prefill**：将长 prompt 按固定大小（如 2048/4096/8192 token）分块，逐块 forward，每块输出累积到 `past_key_values`，降低单次峰值激活内存。

**SGLang 实现要点**：
- `--chunked-prefill-size`（默认 8192），可降至 4096/2048 应对 OOM。
- 激活内存：O(batch_size × chunk_size × hidden_dim)。
- 代价：长 prompt 整体 prefill 变慢约 20–30%（更多 forward 次数）。

**VLLM 实现要点**：
- `enable_chunked_prefill`、`max_num_partial_prefills`、`long_prefill_token_threshold`。
- 多个序列可同时处于“部分 prefill”状态，避免单个长 prompt 阻塞队列。

### 实现要点（可移植到本项目）

| 组件 | 说明 |
|------|------|
| 分块阈值 | 如 `seq_len > CHUNK_SIZE`（如 2048）时启用分块 |
| 分块 forward | `input_ids` 切分为 `[chunk1, chunk2, ...]`，按块逐次 forward，`past_key_values` 串行传递 |
| KV 累积 | 每块输出 `past_key_values` 作为下一块输入，最后一块得到完整 prefill KV |
| FlexKV 集成 | 若 prefix 命中 FlexKV，可只对未命中部分做 chunked prefill |

### 在本项目中的可行性与难度

| 维度 | 评估 |
|------|------|
| 可行性 | 高；HF 模型原生支持 `past_key_values` 链式传递 |
| 实现难度 | **中** |

**实现示例（伪代码）**：

```python
def _prefill_chunked(self, token_ids: List[int], chunk_size: int = 4096) -> past_key_values:
    past_kv = None
    for i in range(0, len(token_ids), chunk_size):
        chunk = token_ids[i:i + chunk_size]
        inp = torch.tensor([chunk], device=self.config.device)
        out = self.model(input_ids=inp, past_key_values=past_kv, use_cache=True)
        past_kv = out.past_key_values
    return past_kv
```

与现有 `_generate_with_prefetch` 的配合：先 match/prefetch，对未命中且较长的部分走 chunked prefill，最后从完整 KV 进入 decode。

---

## 3. Request Scheduling（按长度/内存的调度策略）

### 核心思路

- 调度器决定当前轮做 prefill 还是 decode，以及选择哪些请求加入 batch。
- 策略示例：按剩余输出长度、输入长度、预期显存占用等排序或筛选。

**LightLLM 实现要点**：
- Router 维护请求队列，按需选择 prefill/decode。
- “Past-Future Scheduler”：结合历史输出长度分布，估计未来各时刻的 KV 占用，在 queuing 与 eviction 之间折中，在 SLA 约束下可提升约 2–3× goodput。

**SGLang 实现要点**：
- `--schedule-policy lpm`（Longest Prefix Match）：鼓励共享前缀，提高 cache 命中。
- `--schedule-conservativeness`：控制对新请求的激进/保守程度，避免 KV 池过满。

**VLLM 实现要点**：
- `SchedulerConfig`：`max_num_batched_tokens`、`max_num_seqs`、`max_num_partial_prefills` 等。
- 高 `max_num_batched_tokens` 有利于 TTFT，低值有利于 ITL。

### 实现要点（可移植到本项目）

| 组件 | 说明 |
|------|------|
| 请求排序 | 如按 `left_output_len` 升序（短请求优先），或按 prefix 长度（lpm） |
| 显存估计 | `need_max_token_num = (left_out_len * size + cum_run_len).max()`，与 `max_total_token_num` 比较 |
| 策略开关 | 支持 FIFO、SJF（短 job 优先）、LPM 等可选策略 |

**LightLLM 显存估算示例**（来自官方文档）：

```python
# req_list: [(run_len, left_output_len), ...]，按 left_output_len 降序
left_out_len_array = np.array([e[1] for e in req_list])
has_run_len_array = np.array([e[0] for e in req_list])
cum_run_len_array = np.cumsum(has_run_len_array)
size_array = np.arange(1, len(req_list) + 1, 1)
need_max_token_num = (left_out_len_array * size_array + cum_run_len_array).max()
# need_max_token_num <= max_total_token_num 方可加入
```

### 在本项目中的可行性与难度

| 维度 | 评估 |
|------|------|
| 可行性 | 高；与 batch 执行解耦，可独立实现 scheduler 模块 |
| 实现难度 | **中** |

建议在 `FusionEngine` 或统一框架层增加 `RequestScheduler`，对 `UnifiedInferenceRunner` 传入的请求做排序和筛选，再交给现有 batch 逻辑执行。

---

## 4. Prefill-Decode Disaggregation（prefill 与 decode 分离/重叠）

### 核心思路

- Prefill：计算密集，一次性处理整段输入。
- Decode：内存密集，逐 token 生成。
- 将 prefill 与 decode 放在不同实例/进程，可单独调优 TTFT 和 ITL，并避免 prefill 插入导致的 ITL 抖动。

**VLLM 实现要点**：
- 两个 vLLM 实例：prefill 实例、decode 实例。
- `Pipe`：FIFO 张量传输。
- `LookupBuffer`：`insert` / `drop_select` 风格的 KV 存取。
- `Connector`：跨实例 KV 传输（NixlConnector、P2pNcclConnector、OffloadingConnector 等）。
- **注意**：主要改善 tail ITL 和调参灵活性，不直接提升吞吐。

### 实现要点（可移植到本项目）

| 组件 | 说明 |
|------|------|
| 双实例架构 | 进程 A：只做 prefill，输出 KV；进程 B：只做 decode，消费 KV |
| KV 序列化 | 将 `past_key_values` 转为可传输格式（如 numpy/torch + 共享内存或网络） |
| 传输层 | 共享内存、NCCL、UCX、或自定义 RPC |
| FlexKV 角色 | 可将 FlexKV 作为中间 KV 存储，prefill 写入、decode 读取 |

### 在本项目中的可行性与难度

| 维度 | 评估 |
|------|------|
| 可行性 | 低–中；需要双实例 + KV 传输基础设施 |
| 实现难度 | **高** |

主要挑战：
- 需要多进程/多实例部署与编排。
- FlexKV 当前侧重 prefix cache，用于 disaggregation 需扩展写入/读取和生命周期管理。
- 对单机、单卡或小规模部署收益有限。

更适合作为长期架构演进方向，而非短期优先落地项。

---

## 5. Dynamic Batch Size（基于显存的动态 batch 调整）

### 核心思路

- 静态 batch：固定 `batch_size`，易 OOM 或利用率不足。
- 动态 batch：根据当前显存占用和请求特征，动态调整每轮 batch 大小。

**LightLLM 实现要点**：
- Past-Future Scheduler：估计未来时刻的 KV 占用，决定是否接纳新请求。
- 在 SLA 约束下，可比静态策略提升约 8–28% 吞吐、约 22% 容量。

**SGLang 实现要点**：
- `token usage`（KV cache 利用率）、`--schedule-conservativeness`。
- `--mem-fraction-static`：控制模型权重 + KV 池占用的显存比例。

### 实现要点（可移植到本项目）

| 组件 | 说明 |
|------|------|
| 显存探测 | `torch.cuda.memory_allocated()`、`torch.cuda.mem_get_info()` |
| 估算公式 | `tokens_per_request * batch_size * bytes_per_kv_token < available_memory` |
| 动态上限 | 每轮根据剩余显存计算 `max_batch_size`，对排队请求做截断 |
| 保守/激进 | 可配置 `conservativeness`，例如 `batch_cap = estimated_max * 0.9` |

### 在本项目中的可行性与难度

| 维度 | 评估 |
|------|------|
| 可行性 | 高；逻辑清晰，与现有 batch 流程易于集成 |
| 实现难度 | **低** |

**实现示例（伪代码）**：

```python
def _compute_dynamic_batch_size(self, queue: List[Request]) -> int:
    free_mem, total = torch.cuda.mem_get_info()
    # 预留 safety_margin，估算每请求 KV 占用
    bytes_per_token = 2 * num_layers * num_kv_heads * head_dim * 2  # K+V, fp16
    max_tokens = (free_mem * 0.9) / bytes_per_token
    est_tokens_per_req = sum(r.est_tokens for r in queue[:n]) / n if queue else 2048
    return min(len(queue), max(1, int(max_tokens / est_tokens_per_req)))
```

---

## 总结与优先级建议

| 优化 | 核心思路 | 实现难度 | 优先级建议 |
|------|----------|----------|------------|
| **Continuous Batching** | 每步替换完成请求、加入新请求，滚动批处理 | 高 | 中期 |
| **Chunked Prefill** | 长 prompt 分块 forward，累积 KV，降低峰值激活内存 | 中 | **高**（优先） |
| **Request Scheduling** | 按长度/显存排序与筛选，决定 prefill/decode 批次 | 中 | **高** |
| **Prefill-Decode Disaggregation** | 双实例分离 prefill/decode，KV 跨实例传输 | 高 | 长期 |
| **Dynamic Batch Size** | 根据显存动态调整 batch 上限 | 低 | **高**（优先） |

**推荐实施顺序**：
1. **Dynamic Batch Size**：改动小、收益直接。
2. **Chunked Prefill**：对长 prompt 场景显存与稳定性提升明显。
3. **Request Scheduling**：提升调度质量，为后续 continuous batching 打基础。
4. **Continuous Batching**：需重构推理循环，适合在调度和 chunked prefill 稳定后再推进。
5. **Prefill-Decode Disaggregation**：作为架构级演进，按实际部署需求评估。

---

## 参考资料

- [VLLM Disaggregated Prefill](https://docs.vllm.ai/en/latest/features/disagg_prefill.html)
- [VLLM SchedulerConfig](https://docs.vllm.ai/en/latest/api/vllm/config/scheduler.html)
- [SGLang Hyperparameter Tuning](https://docs.sglang.ai/advanced_features/hyperparameter_tuning.html)
- [LightLLM Architecture & Router](https://lightllm-en.readthedocs.io/en/stable/framework/framework.html)
- [LMSYS: Chunked Pipeline in SGLang](https://lmsys.org/blog/2026-01-15-chunked-pipeline/)
- [Past-Future Scheduler (LightLLM)](https://arxiv.org/abs/2507.10150)
