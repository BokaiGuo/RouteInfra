# Capability Receipt Generation

## 概述

Capability Receipt 是 RouteInfra 证据驱动路由的核心组件。每个外部引擎（vLLM、SGLang）必须通过完整的验证流程，生成能力证据，才能被路由层信任和使用。

## 核心理念

**能力必须验证，不能只声明**

RouteInfra 不信任引擎的自我声明，而是通过以下流程验证：

1. **Probe**: 检查引擎可执行性
2. **Process Start**: 启动引擎进程
3. **Readiness Check**: 验证 API 就绪
4. **Smoke Test**: 真实生成验证
5. **Performance Measurement**: 性能基准测试

只有通过所有检查的引擎才能获得 `VERIFIED` 状态的 receipt。

## 使用 CLI 工具生成 Receipt

### 基础用法

```bash
python -m routeinfra.tools.cli_generate_receipt \
    --engine vllm \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --device cuda:0 \
    --port 8000 \
    --output receipts/vllm_qwen.json
```

### 参数说明

- `--engine`: 引擎类型（`vllm` 或 `sglang`）
- `--model`: HuggingFace 模型 ID
- `--device`: 运行设备（如 `cuda:0`、`cpu`）
- `--port`: 引擎服务端口（默认 8000）
- `--timeout`: 超时时间（秒，默认 120）
- `--output`: 输出 receipt JSON 文件路径
- `--prompt`: 烟雾测试提示词（可选）
- `--max-tokens`: 烟雾测试最大 token 数（可选）

### 示例输出

成功时：

```
Generating capability receipt for vllm...
  Model: Qwen/Qwen2.5-1.5B-Instruct
  Device: cuda:0
  Port: 8000

✅ Receipt generation SUCCESSFUL
   Receipt ID: cap-a1b2c3d4...
   Node ID: vllm@cuda:0
   State: verified
   Checks: {'load': True, 'generate': True, 'probe': True}
   Metrics: {'smoke_duration_s': 2.5, 'throughput_tokens_per_s': 45.2}

Receipt saved to: receipts/vllm_qwen.json
```

失败时：

```
❌ Receipt generation FAILED
   Receipt ID: cap-x1y2z3...
   Node ID: vllm@cuda:0
   State: unavailable
   Failure Code: runtime_unhealthy
   Failure Detail: Readiness check failed

Receipt saved to: receipts/vllm_qwen.json
```

## Receipt 结构

生成的 receipt JSON 包含以下信息：

```json
{
  "receipt_id": "cap-a1b2c3d4...",
  "node_id": "vllm@cuda:0",
  "state": "verified",
  "runtime_version": "vllm",
  "runtime_fingerprint": "abc123...",
  "device_fingerprint": "cuda:0",
  "model": {
    "variant_id": "Qwen2.5-1.5B-Instruct",
    "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
    "revision": "main",
    "dtype": "auto",
    ...
  },
  "profile": {
    "profile_id": "vllm-cuda:0",
    "engine": "vllm",
    "backend": "vllm",
    "device_kind": "cuda",
    ...
  },
  "checks": {
    "load": true,
    "generate": true,
    "probe": true
  },
  "metrics": {
    "smoke_duration_s": 2.5,
    "throughput_tokens_per_s": 45.2
  },
  "issued_at": "2024-01-15T10:30:00Z",
  "expires_at": "2024-01-16T10:30:00Z"
}
```

## 编程方式生成 Receipt

### Python API

```python
from routeinfra.tools.generate_receipt import (
    ReceiptGenerationConfig,
    generate_capability_receipt,
    save_receipt_to_file,
)

# 创建配置
config = ReceiptGenerationConfig(
    engine="vllm",
    model_id="Qwen/Qwen2.5-1.5B-Instruct",
    device="cuda:0",
    port=8000,
    timeout_s=120,
)

# 生成 receipt
receipt = generate_capability_receipt(config)

# 检查状态
if receipt.is_valid_at():
    print(f"✅ Engine verified: {receipt.node_id}")
    print(f"Checks: {receipt.checks}")
    print(f"Metrics: {dict(receipt.metrics)}")
else:
    print(f"❌ Engine unavailable: {receipt.failure_code}")
    print(f"Detail: {receipt.failure_detail}")

# 保存到文件
save_receipt_to_file(receipt, "receipt.json")
```

## Receipt 验证

### 检查 Receipt 有效性

```python
from datetime import datetime
from routeinfra.contracts import CapabilityState

# 检查状态
if receipt.state == CapabilityState.VERIFIED:
    print("Receipt is verified")

# 检查是否过期
if receipt.is_valid_at(datetime.now()):
    print("Receipt is still valid")
else:
    print("Receipt has expired")

# 检查特定能力
if receipt.checks.get("generate"):
    print("Engine can generate text")
```

## 最佳实践

### 1. Receipt 缓存策略

- Receipt 默认有效期为 24 小时
- 在路由层缓存有效的 receipt，避免重复验证
- 在 receipt 即将过期前重新生成

### 2. 故障处理

- 生成失败时，receipt 状态为 `UNAVAILABLE`
- 检查 `failure_code` 和 `failure_detail` 诊断问题
- 常见故障：
  - `RUNTIME_UNHEALTHY`: 引擎进程启动失败或就绪检查失败
  - 端口冲突：确保端口未被占用
  - 内存不足：检查设备可用内存

### 3. 性能优化

- 并行生成多个引擎的 receipt
- 在后台定期刷新 receipt
- 使用较短的超时时间避免阻塞

## 下一步

- 查看 [External Engine Integration Guide](EXTERNAL_ENGINE_INTEGRATION.md) 了解如何集成外部引擎
- 查看 [Quick Start](../QUICKSTART.md) 了解完整工作流程
