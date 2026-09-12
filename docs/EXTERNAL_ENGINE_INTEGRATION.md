# 外部引擎集成指南

## 概览

RouteInfra 支持通过插件系统集成外部推理引擎。本文档说明如何为 vLLM、SGLang、Ollama、TensorRT-LLM 等引擎生成和管理 capability receipts。

## 支持的引擎

| 引擎 | 状态 | 插件实现 | Receipt 生成 |
|------|------|----------|--------------|
| FusionInfer | ✅ 已验证 | `routeinfra.core.engines.fusion_infer` | ✅ |
| Baseline (HF) | ✅ 已验证 | `routeinfra.core.engines.baseline` | ✅ |
| vLLM | 🔧 框架就绪 | `routeinfra.adapters.vllm` | 📝 待实现 |
| SGLang | 🔧 框架就绪 | `routeinfra.adapters.sglang` | 📝 待实现 |
| Ollama | 🔧 框架就绪 | `routeinfra.adapters.ollama` | 📝 待实现 |
| TensorRT-LLM | ⚠️ ABI 不兼容 | `routeinfra.adapters.tensorrt` | ❌ 阻塞 |

---

## 1. vLLM 集成

### 1.1 安装 vLLM

```bash
pip install vllm>=0.6.0
```

### 1.2 Runtime Adapter

vLLM adapter 已实现在 `routeinfra/adapters/vllm_adapter.py`:

```python
class VLLMRuntimeAdapter(RuntimeAdapter):
    def probe_executable(self) -> bool:
        """检查 vllm 可执行"""
        try:
            import vllm
            return True
        except ImportError:
            return False
    
    def start_process(self, model_path: str, config: dict) -> subprocess.Popen:
        """启动 vLLM 服务器"""
        cmd = [
            "python", "-m", "vllm.entrypoints.openai.api_server",
            "--model", model_path,
            "--host", "0.0.0.0",
            "--port", str(config.get("port", 8000)),
            "--dtype", config.get("dtype", "auto"),
        ]
        return subprocess.Popen(cmd)
    
    def check_readiness(self, base_url: str) -> bool:
        """检查 /v1/models 是否就绪"""
        try:
            resp = requests.get(f"{base_url}/v1/models", timeout=5)
            return resp.status_code == 200
        except:
            return False
    
    def generate_smoke_test(self, base_url: str, model_id: str) -> bool:
        """真实生成烟测"""
        try:
            resp = requests.post(
                f"{base_url}/v1/completions",
                json={"model": model_id, "prompt": "Hello", "max_tokens": 10},
                timeout=30,
            )
            return resp.status_code == 200 and "choices" in resp.json()
        except:
            return False
```

### 1.3 生成 Capability Receipt

```bash
# 运行 vLLM receipt 生成
python -m routeinfra.tools.generate_receipt \
  --engine vllm \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --device cuda:0 \
  --output receipts/vllm_qwen2.5_1.5b_cuda0.json
```

**预期输出**:
```json
{
  "status": "verified",
  "model_id": "qwen2.5-1.5b",
  "engine": "vllm",
  "device": "cuda:0",
  "timestamp": 1726234567.89,
  "evidence": {
    "probe": "passed",
    "process_start": "passed",
    "readiness_check": "passed",
    "smoke_test": "passed",
    "throughput_tokens_per_s": 2347.5,
    "ttft_ms": 52.3,
    "tpot_ms": 12.7
  },
  "evidence_hash": "sha256:abc123..."
}
```

### 1.4 已知问题

- ⚠️ vLLM 版本兼容性 (0.6+ 推荐)
- ⚠️ CUDA 版本要求 (12.1+)
- ⚠️ 内存占用较大

---

## 2. SGLang 集成

### 2.1 安装 SGLang

```bash
pip install sglang[all]>=0.3.0
```

### 2.2 Runtime Adapter

SGLang adapter 已实现在 `routeinfra/adapters/sglang_adapter.py`:

```python
class SGLangRuntimeAdapter(RuntimeAdapter):
    def start_process(self, model_path: str, config: dict) -> subprocess.Popen:
        """启动 SGLang 服务器"""
        cmd = [
            "python", "-m", "sglang.launch_server",
            "--model-path", model_path,
            "--host", "0.0.0.0",
            "--port", str(config.get("port", 8000)),
            "--dtype", config.get("dtype", "auto"),
        ]
        
        # SGLang 特有配置
        if config.get("enable_radix_attention", True):
            cmd.append("--enable-radix-attention")
        
        return subprocess.Popen(cmd)
```

### 2.3 生成 Capability Receipt

```bash
# 运行 SGLang receipt 生成
python -m routeinfra.tools.generate_receipt \
  --engine sglang \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --device cuda:0 \
  --enable-radix-attention \
  --output receipts/sglang_qwen2.5_1.5b_cuda0.json
```

### 2.4 RadixAttention 验证

SGLang 的 RadixAttention 需要特殊验证：

```python
# 验证 prefix 复用
receipt = verify_radix_attention(
    model="qwen2.5-1.5b",
    prefix="The quick brown fox",
    completions=["jumps over", "runs through", "walks beside"],
)

assert receipt["prefix_cache_hit"] == True
assert receipt["cache_tokens_reused"] > 0
```

---

## 3. Ollama 集成

### 3.1 安装 Ollama

```bash
# Linux/Mac
curl -fsSL https://ollama.com/install.sh | sh

# 启动服务
ollama serve
```

### 3.2 Runtime Adapter

Ollama adapter 已实现在 `routeinfra/adapters/ollama_adapter.py`:

```python
class OllamaRuntimeAdapter(RuntimeAdapter):
    def check_readiness(self, base_url: str = "http://localhost:11434") -> bool:
        """检查 Ollama 服务是否就绪"""
        try:
            resp = requests.get(f"{base_url}/api/tags")
            return resp.status_code == 200
        except:
            return False
    
    def load_model(self, model_name: str) -> bool:
        """加载模型到 Ollama"""
        try:
            resp = requests.post(
                "http://localhost:11434/api/pull",
                json={"name": model_name},
            )
            return resp.status_code == 200
        except:
            return False
```

### 3.3 生成 Capability Receipt

```bash
# Ollama 需要先拉取模型
ollama pull qwen2.5:1.5b

# 生成 receipt
python -m routeinfra.tools.generate_receipt \
  --engine ollama \
  --model qwen2.5:1.5b \
  --device cpu \
  --output receipts/ollama_qwen2.5_1.5b_cpu.json
```

### 3.4 已知限制

- ❌ 不支持 KV Cache export (opaque runtime)
- ❌ 性能低于 vLLM/SGLang
- ✅ 部署简单，适合本地实验

---

## 4. TensorRT-LLM 集成

### 4.1 当前状态

⚠️ **阻塞**: TensorRT-LLM 与当前 PyTorch/CUDA 环境 ABI 不兼容

**错误信息**:
```
ImportError: libtensorrt_llm.so: undefined symbol: _ZN3c104cuda9SetDeviceEi
```

### 4.2 解决方案 (待实施)

**选项 1: 容器化**
```bash
# 使用官方 Docker 镜像
docker pull nvcr.io/nvidia/tensorrt-llm:24.01-py3

# 在容器中运行 RouteInfra
docker run --gpus all -v $(pwd):/workspace \
  nvcr.io/nvidia/tensorrt-llm:24.01-py3 \
  python -m routeinfra.tools.generate_receipt \
    --engine tensorrt_llm \
    --model qwen2.5-1.5b
```

**选项 2: 独立进程**
```python
# TensorRT-LLM 作为独立服务运行
# RouteInfra 通过 HTTP API 调用

class TensorRTLLMAdapter(RuntimeAdapter):
    def start_process(self, model_path: str, config: dict):
        # 启动 TensorRT-LLM 服务器
        cmd = ["trtllm-serve", "--model", model_path, ...]
        return subprocess.Popen(cmd)
```

### 4.3 优势

- ⚡ 极致性能 (比 vLLM 快 20-50%)
- 🎯 NVIDIA 官方支持
- 🔧 量化优化 (INT8, FP8, INT4)

---

## 5. Capability Receipt 矩阵

### 5.1 当前状态

| 引擎 | Qwen2.5-1.5B | Qwen2.5-3B | Llama3-8B | Mixtral-8x7B |
|------|--------------|------------|-----------|--------------|
| FusionInfer | ✅ | ✅ | 📝 | 📝 |
| Baseline | ✅ | ✅ | 📝 | 📝 |
| vLLM | 📝 | 📝 | 📝 | 📝 |
| SGLang | 📝 | 📝 | 📝 | 📝 |
| Ollama | 📝 | 📝 | 📝 | 📝 |
| TensorRT-LLM | ❌ | ❌ | ❌ | ❌ |

**图例**:
- ✅ 已验证
- 📝 待实施
- ❌ 阻塞

### 5.2 生成 Receipt 矩阵

```bash
# 批量生成 receipts
python scripts/generate_receipt_matrix.py \
  --engines vllm,sglang,ollama,fusion_infer \
  --models qwen2.5-1.5b,qwen2.5-3b,llama3-8b \
  --devices cuda:0,cpu \
  --output receipts/
```

**预期输出**:
```
receipts/
├── vllm_qwen2.5_1.5b_cuda0.json
├── vllm_qwen2.5_3b_cuda0.json
├── sglang_qwen2.5_1.5b_cuda0.json
├── ollama_qwen2.5_1.5b_cpu.json
└── fusion_infer_qwen2.5_1.5b_cuda0.json
```

---

## 6. Receipt 验证

### 6.1 验证工具

```bash
# 验证 receipt 完整性
python -m routeinfra.tools.verify_receipt \
  receipts/vllm_qwen2.5_1.5b_cuda0.json

# 输出
✓ Status: verified
✓ Evidence hash: valid
✓ Timestamp: 2026-09-13 14:23:45
✓ All lifecycle checks passed
```

### 6.2 Receipt 过期策略

```python
# Receipt 有效期配置
receipt_config = {
    "ttl_seconds": 86400,  # 24 小时
    "require_revalidation": True,
    "allow_experimental": False,
}

# 检查 receipt 是否过期
if receipt.timestamp < time.time() - receipt_config["ttl_seconds"]:
    status = ReceiptStatus.EXPIRED
```

---

## 7. 集成 Checklist

### 7.1 新引擎集成步骤

- [ ] **1. 实现 RuntimeAdapter**
  - [ ] `probe_executable()`
  - [ ] `start_process()`
  - [ ] `check_readiness()`
  - [ ] `generate_smoke_test()`

- [ ] **2. 注册插件**
  ```python
  # setup.py
  entry_points={
      "routeinfra.plugins.engines": [
          "my_engine = my_package.adapter:MyEngineFactory"
      ]
  }
  ```

- [ ] **3. 生成 Capability Receipt**
  ```bash
  python -m routeinfra.tools.generate_receipt \
    --engine my_engine \
    --model qwen2.5-1.5b \
    --device cuda:0
  ```

- [ ] **4. 测试验证**
  ```bash
  pytest tests/test_my_engine_adapter.py -v
  ```

- [ ] **5. 文档更新**
  - [ ] 更新 EXTERNAL_ENGINE_INTEGRATION.md
  - [ ] 添加使用示例
  - [ ] 更新 receipt 矩阵

### 7.2 验证标准

一个合格的 receipt 必须包含：

1. ✅ **Probe**: 命令/包可执行
2. ✅ **Process Start**: 进程启动成功
3. ✅ **Readiness**: API 端点就绪
4. ✅ **Smoke Test**: 真实生成成功
5. ✅ **Performance**: 吞吐量 > 最低阈值

---

## 8. 已知问题与解决方案

### 8.1 vLLM

**问题**: CUDA OOM
```
OutOfMemoryError: CUDA out of memory
```

**解决**:
```bash
# 减少 gpu_memory_utilization
python -m vllm.entrypoints.openai.api_server \
  --model qwen2.5-7b \
  --gpu-memory-utilization 0.8  # 默认 0.9
```

### 8.2 SGLang

**问题**: RadixAttention 内存泄漏
```
RadixCache memory leak detected
```

**解决**:
```bash
# 定期清理 cache
--cache-cleanup-interval 3600
```

### 8.3 Ollama

**问题**: 模型未加载
```
Error: model not found
```

**解决**:
```bash
# 先拉取模型
ollama pull qwen2.5:1.5b
```

### 8.4 TensorRT-LLM

**问题**: ABI 不兼容

**解决**: 使用 Docker 容器或独立环境

---

## 9. 下一步计划

### 9.1 短期 (1-2 周)

- [ ] 完成 vLLM receipt 矩阵 (3 个模型 × CUDA)
- [ ] 完成 SGLang receipt 矩阵 (3 个模型 × CUDA)
- [ ] 完成 Ollama receipt 矩阵 (3 个模型 × CPU)

### 9.2 中期 (1-2 月)

- [ ] 解决 TensorRT-LLM ABI 问题
- [ ] 集成 Mooncake KV Transport
- [ ] 支持更多模型 (Llama3, Mixtral, DeepSeek)

### 9.3 长期 (3-6 月)

- [ ] 自动化 receipt 生成和验证
- [ ] 集成 CI/CD pipeline
- [ ] 云端 receipt 仓库

---

## 10. 参考资源

- [vLLM 文档](https://docs.vllm.ai/)
- [SGLang 文档](https://sgl-project.github.io/)
- [Ollama 文档](https://github.com/ollama/ollama)
- [TensorRT-LLM 文档](https://github.com/NVIDIA/TensorRT-LLM)
- [RouteInfra 插件开发指南](./PLUGIN_DEVELOPMENT.md)

---

**更新时间**: 2026-09-13  
**维护者**: RouteInfra Team  
**状态**: 🔧 开发中
