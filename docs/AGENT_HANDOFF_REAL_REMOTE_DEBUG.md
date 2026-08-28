# Real Remote Debug Handoff

这份文档给下一个 agent 用，目标是让它在不重走整段历史的前提下，直接接手 `real_remote_hybrid` / FlexKV / vLLM frontdoor 排查。

## 当前结论

已经确认的事实：

- `real_remote_hybrid` 的真实 artifact 已经至少跑通一轮，非 `mock://` backend 证据成立。
- benchmark artifact 现在会自动写出真实性字段：
  - `actual_prompt_token_stats`
  - `model_identity`
  - `gpu_topology`
  - `remote_backend_identity`
  - `remote_backend_mode`
- warmup 路径已经从 `chat template` 切回 `raw prompt + cache_salt(scope)`。
- benchmark lookup 路径已经把 dataset 里的 `scope` 显式映射为 FlexKV `namespace=[scope]`。
- 但 `matched/effective hit` 还没有被成功拉起来。

当前最重要的未解问题：

- 第一条 shared-prefix 的长 raw prompt 打到 live vLLM/FlexKV server 时，会出现 `4xx/5xx` 异常。
- 之前一部分 `502` 观测受“旧端口监听者”和“错误的 route monkeypatch”污染，已经纠正。
- 最新的前门追踪 patch 已经补到：
  - `build_app -> 最外层 ASGI middleware`
  - `uvicorn RequestResponseCycle.run_asgi`
  - `validate_json_request`
  - `create_completion / create_tokenize`
  - `preprocess_completion / preprocess_cmpl / render_cmpl_async`
- trace 文件如果只有 `installed`，通常意味着请求没有走进当前这条 traced server 的 Python request path。

## 这轮改过的代码

### 真实性字段 / evidence 结构

- `routeinfra/benchmark/harness.py`
- `routeinfra/core/data.py`
- `routeinfra/benchmark/evidence.py`
- `routeinfra/benchmark/validator.py`
- `routeinfra/examples/real_evidence_validate.py`
- `routeinfra/benchmark/real_evidence.py`

### remote cache / namespace / warmup

- `routeinfra/fusion_infer/kv_controller/remote_kv.py`
  - `scope -> namespace=[scope]`
- `routeinfra/examples/benchmark.py`
  - 增加 `--remote-kv-dp-client-id`
- `scripts/warm_real_remote_cache.py`
  - 默认走 `raw /v1/completions`
  - 把 dataset 里的 `scope` 作为 `cache_salt`

### 前门追踪

- `sitecustomize.py`
- `routeinfra/debug/vllm_frontdoor_trace.py`
- `scripts/launch_vllm_frontdoor_trace_server.sh`
- `scripts/repro_long_prompt_completion.py`
- `scripts/probe_vllm_frontdoor_threshold.py`

### 测试

- `tests/test_remote_cache_namespace.py`
- `tests/test_benchmark_harness.py`
- `tests/test_real_evidence_templates.py`
- `tests/test_real_evidence_runner.py`
- `tests/test_evidence_report.py`
- `tests/test_real_evidence_validator.py`

## 已经修过的坑

### 1. FlexKV client bug

本地 `/tmp/FlexKV` 副本里补过一个兼容修复：

- `flexkv/server/client.py`
  - 增加 `cancel_tasks()`，内部调用原本存在的 `cancel_task()`

否则某些 warmup 请求会在 vLLM/FlexKV 内部直接触发异常。

### 2. remote model config 不完整

benchmark 现在会自动给 `remote_kv_model_config` 补：

- `dtype`
- `tp_size`
- `dp_size`

否则 `RegisterDPClientRequest` 会因为 `ModelConfig.dtype mismatch` 被服务端拒绝。

### 3. dp_client_id 冲突

warmup 和 benchmark 共用 `dp_client_id=0` 时，会发生 task id 空间冲突。

现在 benchmark 支持：

- `--remote-kv-dp-client-id <id>`

建议 warmup 保持 `0`，benchmark 改成 `1`。

### 4. 错误的 route monkeypatch

曾经直接替换过 FastAPI route endpoint，导致：

- `/v1/completions` 返回 `400`
- 错误内容表现为 `request/raw_request` 被当成 query 参数缺失

这个 route-level patch 已经撤掉。现在追踪应只依赖：

- `build_app` 包一层 ASGI middleware
- uvicorn `run_asgi`
- serving/render 级函数 monkeypatch

## 关键产物位置

### 成功拿到的 real remote artifact

- `benchmark_results/real_evidence/live_remote_hybrid_20260422_1716/`
- `benchmark_results/real_evidence/live_remote_hybrid_20260422_1720/`

说明：

- `1716` 这一轮证明了真实 backend 证据链是通的
- `1720` 这一轮是在尝试 warmup/namespace 对齐后重跑，但 hit 仍未拉起

### 本地调试输入

- `data/real_remote_hybrid.local.jsonl`
  - 当前最重要的 shared-prefix workload
- `data/real_remote_hybrid.first2.jsonl`
  - 如存在，可用于缩小实验面

### 临时调试日志

这些文件都在 `/tmp/`，不保证长期存在：

- `/tmp/vllm_frontdoor_trace.jsonl`
- `/tmp/vllm_frontdoor_trace_server.log`
- `/tmp/vllm_frontdoor_curl_verbose.log`
- `/tmp/vllm_frontdoor_ss.log`
- `/tmp/vllm_frontdoor_lsof.log`
- `/tmp/vllm_frontdoor_strace.log`

## 最新证据链判断

### 已证伪

- “问题在 benchmark 没有把 scope 传给 remote namespace”
  - 已修
- “问题只是不走 raw prompt，而是被 chat template 污染”
  - 已修
- “问题只是 `dp_client_id` 冲突”
  - 已修
- “问题只在 `preprocess_completion/preprocess_cmpl/render_cmpl_async`”
  - 当前证据不足以支持，至少不是唯一根因

### 仍待确认

- `POST /v1/completions` 的长 raw prompt 是否真正打到了“当前这条 traced server”
- 当前观测到的 `4xx/5xx` 是不是来自：
  - 当前 traced server
  - 旧残留监听者
  - uvicorn/app 之前的链路层

## 推荐接手顺序

### Step 1: 先确认 18081 的唯一监听者

在任何复现前，先清理：

```bash
pkill -f VLLM::EngineCore || true
pkill -f vllm.entrypoints.openai.api_server || true
```

然后检查：

```bash
ss -ltnp | rg 18081
lsof -nP -iTCP:18081 -sTCP:LISTEN
```

只有在 `18081` 明确只对应当前新起的 traced server 时，后续 trace/access log 才有解释力。

### Step 2: 起 traced server

```bash
ROUTEINFRA_VLLM_FRONTDOOR_TRACE=1 \
ROUTEINFRA_VLLM_FRONTDOOR_TRACE_PATH=/tmp/vllm_frontdoor_trace.jsonl \
bash scripts/launch_vllm_frontdoor_trace_server.sh
```

### Step 3: 先打一个短 raw prompt sanity check

建议先用 `scripts/repro_long_prompt_completion.py` 或 `curl` 打一个很短的 raw prompt，确认：

- `/v1/models` 正常
- `/v1/completions` 能返回 `200`
- `/tmp/vllm_frontdoor_trace.jsonl` 里至少出现：
  - `uvicorn.*.run_asgi`
  - `asgi_middleware`
  - `validate_json_request`
  - `create_completion`

如果短请求 trace 都没有，说明 traced server 根本没接到请求，先不要继续长 prompt。

### Step 4: 再打第一条长 raw prompt

```bash
python scripts/repro_long_prompt_completion.py \
  --dataset data/real_remote_hybrid.local.jsonl \
  --line 1 \
  --base-url http://127.0.0.1:18081 \
  --mode completions \
  --timeout-s 120
```

然后立刻查看：

```bash
tail -n 120 /tmp/vllm_frontdoor_trace.jsonl
tail -n 120 /tmp/vllm_frontdoor_trace_server.log
```

### Step 5: 如果长请求仍然没有 trace 事件

这通常说明：

- 请求没有进入当前 traced server 的 Python 路径

这时优先继续做连接层取证，而不是继续 patch app：

- `curl -v`
- `ss -ltnp`
- `lsof -i :18081`

## 对下一个 agent 的提醒

- 不要再直接 monkeypatch FastAPI route endpoint 的函数签名。
  - 这会破坏依赖注入，制造假的 `400 Bad Request`。
- 所有关于 `502` 的判断，都必须先满足一个前提：
  - `18081` 的唯一监听者就是当前这轮 traced server
- `/tmp/FlexKV` 的改动不是仓库内版本控制内容。
  - 如果环境重置，`cancel_tasks()` 补丁可能需要重新打。
- 不要把“真实 backend 已接通”和“真实 hit 已证实”混为一谈。
  - 目前前者成立，后者不成立。

## 当前最合理的下一步

如果还有一次机会继续往下做，优先顺序应该是：

1. 用“确认唯一监听者”的前提下，重跑短 prompt 和长 prompt 的 traced 复现
2. 如果短 prompt 有 trace、长 prompt 没 trace：
   - 继续抓连接层
3. 如果长 prompt 进入了 `preprocess_completion/preprocess_cmpl`：
   - 再回到 object diff / exception 定位

一句话总结：

- 先把“请求到底打到了谁”坐实，再谈“它在 Python 里死在哪”。  
