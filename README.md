# RouteInfra

**Evidence-Gated Execution and State Placement for LLM Programs**

[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)

RouteInfra is an open-source, self-hosted control plane evolving toward a
**distributed operating system for stateful LLM programs**. It jointly reasons
about models, execution compositions, devices, KV/state locality, topology, and
SLOs under expiring evidence—not component declarations alone.

RouteInfra 正在从证据驱动的 request/composition router 演进为面向有状态
**LLM programs** 的分布式执行内核：联合放置下一段计算及其可恢复状态。

The current implemented foundation is request-level evidence routing,
component composition, RouteIR, and the FusionInfer research backend. ProgramIR,
continuation checkpoint/resume, Semantic DMA, and workflow-level receipts are
roadmap capabilities, not current production claims. See the
[Program OS vision](docs/PROGRAM_OS_VISION.md) and [roadmap](ROADMAP.md).

RouteInfra also preserves a research track for **LLM-guided verified
performance evolution**: Profile-Guided ReAct, symbolic counterexample feedback,
measured performance feedback, and non-monotonic candidate search, built by reusing the
existing RouteIR, kernel autotuning, benchmark, and evidence surfaces. An
executable local harness now connects candidate artifacts, isolated build and
test commands, MLIR/Z3 checks, baseline profiling, and ReAct search. Its exact
scope and proof/measurement limits are documented in the
[harness guide](docs/PERFORMANCE_EVOLUTION_HARNESS.md) and
[Dual-Oracle research proposal](docs/DUAL_ORACLE_RESEARCH_PROPOSAL.md). This is
not yet a general-purpose HPC coding agent or a production capability.

The [decision-aware optimization track](docs/DECISION_EVOLUTION.md) studies
when to measure, act or stop under explicit resource costs. Serving experiments
and kernel evolution share evidence conventions but have separate acceptance gates.

---

## 🎯 What is RouteInfra?

RouteInfra addresses **multi-engine routing** across heterogeneous infrastructure
using measured evidence and configured SLO constraints.

```
Traditional:  Client → vLLM (locked to one engine)

RouteInfra:   Client → RouteInfra → [vLLM, SGLang, Ollama, FusionInfer]
                                     ↑ Evidence-driven, SLO-aware routing
```

### Core Value Proposition

1. **Evidence Over Declaration**: Capabilities are verified through smoke tests, not just claimed
2. **SLO-Driven Routing**: Route based on cost, latency, quality constraints
3. **Failure Transparency**: Structured failure codes (OOM, ABI_MISMATCH) instead of opaque errors
4. **Multi-Engine Flexibility**: One API, multiple backends, automatic fallback

---

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/your-org/routeinfra.git
cd routeinfra
pip install -e .
```

### 5-Minute Demo

```bash
# 1. Generate capability receipt for an engine
routeinfra-generate-receipt \
  --engine vllm \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --device cuda:0 \
  --output receipt.json

# 2. Run inference with FusionInfer engine
routeinfra-infer \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --framework fusion_infer \
  --input-len 64 --output-len 32

# 3. Run tests to verify installation
pytest tests/ -v
```

See **[QUICKSTART.md](QUICKSTART.md)** for detailed walkthrough.

---

## 📊 Performance

RouteInfra does not claim general throughput parity with vLLM. Only compare runs
with matching model revision, hardware, runtime versions and workload, and with
raw timings and a recorded commit. [BENCHMARK.md](BENCHMARK.md) contains historical
reports and estimates; these are not release guarantees.

---

## 🏗️ Architecture

### High-Level Components

```
┌─────────────┐
│   Client    │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│ Controller  │  Issues execution plans
└──────┬──────┘
       │
       ▼
┌─────────────┐
│   Router    │  Evidence-driven routing
└──────┬──────┘  + SLO constraint filtering
       │         + Pareto frontier optimization
       │
       ▼
┌─────────────┐
│    Agent    │  Executes inference
└──────┬──────┘
       │
       ▼
┌─────────────┐
│  Adapter    │  Engine lifecycle management
└──────┬──────┘
       │
   ┌───┴────┐
   ▼        ▼
┌──────┐ ┌──────┐
│ vLLM │ │SGLang│
│Ollama│ │Fusion│
└──────┘ └──────┘
```

### Key Design Principles

1. **Evidence-Driven**: CapabilityReceipts prove engine+model+device works
2. **Fail-Closed Composition**: Missing capability = routing failure
3. **Plugin Extensibility**: New engines via entry points
4. **SLO Awareness**: Route based on max_cost, max_ttft_ms, min_quality

---

## 🔧 Core Features

### 1. Capability Receipt System

Cryptographic verification that an engine+model+device configuration works:

```python
from routeinfra.tools.generate_receipt import (
    ReceiptGenerationConfig,
    generate_capability_receipt,
)

config = ReceiptGenerationConfig(
    engine="vllm",
    model_id="Qwen/Qwen2.5-1.5B-Instruct",
    device="cuda:0",
    port=8000,
)

receipt = generate_capability_receipt(config)

if receipt.is_valid_at():
    print(f"✅ Verified: {receipt.checks}")
    print(f"Throughput: {receipt.metrics['throughput_tokens_per_s']}")
else:
    print(f"❌ Failed: {receipt.failure_code}")
```

### 2. Evidence-Driven Router

Routes requests based on verified capabilities and SLO constraints:

```python
from routeinfra.evidence.router import EvidenceRouter
from routeinfra.contracts import RouteRequest, SLOConstraints

router = EvidenceRouter(receipts=[receipt1, receipt2])

request = RouteRequest(
    model_id="qwen2.5-7b",
    constraints=SLOConstraints(
        max_cost=0.01,
        max_ttft_ms=100,
    ),
)

plan = router.route(request)
# Returns best engine based on evidence + constraints
```

### 3. FusionInfer Engine

Built-in inference engine with:
- **Paged KV Cache**: Block-based memory management with fused operations
- **Continuous Batching**: True request batching with padding
- **FlashAttention-2**: 20-30% performance boost
- **Fused KV Operations**: 1.5-2x faster cache operations, 67% fewer operations
- **DynamicCache**: Compatible with Transformers 4.57+

### 4. Production Features

- **Prometheus Metrics**: `/metrics` endpoint for monitoring
- **Health Checks**: `/health` and `/ready` for Kubernetes
- **Structured Logging**: Configurable levels, JSON formatting
- **Graceful Shutdown**: SIGTERM/SIGINT handlers
- **Version Management**: `--version` flag on all CLI tools
- **Error Tracking**: Stage-based error reporting with cause chains

---

## 📚 Documentation

### Essential Reading

- **[QUICKSTART.md](QUICKSTART.md)** - 5-minute getting started guide
- **[ARCHITECTURE.md](ARCHITECTURE.md)** - Current architecture and target program kernel
- **[docs/PROGRAM_OS_VISION.md](docs/PROGRAM_OS_VISION.md)** - LLM Program OS thesis, contracts, and evidence boundary
- **[docs/DUAL_ORACLE_RESEARCH_PROPOSAL.md](docs/DUAL_ORACLE_RESEARCH_PROPOSAL.md)** - Original insight, dual-oracle method, formal/SWE bridge, experiments, and roadmap
- **[docs/PERFORMANCE_EVOLUTION_HARNESS.md](docs/PERFORMANCE_EVOLUTION_HARNESS.md)** - Run candidate build, verifier, baseline, and profile stages locally
- **[ROADMAP.md](ROADMAP.md)** - Evidence-gated delivery stages
- **[RELEASE_v0.2.0.md](RELEASE_v0.2.0.md)** - Complete v0.2.0 release summary
- **[RELEASE_v0.1.0.md](RELEASE_v0.1.0.md)** - v0.1.0 foundation release
- **[CHANGELOG.md](CHANGELOG.md)** - Version history and roadmap

### Deep Dives

- **[COMPARISON.md](COMPARISON.md)** - vs vLLM/SGLang/Mooncake positioning
- **[BENCHMARK.md](BENCHMARK.md)** - Performance methodology and results
- **[PERFORMANCE_IMPROVEMENTS.md](PERFORMANCE_IMPROVEMENTS.md)** - Optimization details
- **[docs/KV_CACHE_OPTIMIZATION.md](docs/KV_CACHE_OPTIMIZATION.md)** - KV cache fused operations
- **[PRODUCTION_READINESS.md](PRODUCTION_READINESS.md)** - Deployment guide

### Integration Guides

- **[docs/EXTERNAL_ENGINE_INTEGRATION.md](docs/EXTERNAL_ENGINE_INTEGRATION.md)** - Integrate vLLM/SGLang/Ollama
- **[docs/RECEIPT_GENERATION.md](docs/RECEIPT_GENERATION.md)** - Receipt generation workflow

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test suites
pytest tests/test_evidence_router.py -v
pytest tests/test_generate_receipt.py -v
pytest tests/test_runtime_adapter.py -v

# Run with coverage
pytest tests/ --cov=routeinfra --cov-report=html
```


---

## 🎯 Use Cases

### ✅ Good Fit

- **Multi-cloud deployments**: Different engines in different regions
- **Cost optimization**: Route expensive models only when quality is needed
- **Experimentation**: Compare engines without changing client code
- **Heterogeneous infrastructure**: Mix of GPU types, devices, engines

### ❌ Not a Good Fit

- **Single-engine production**: Just use vLLM/SGLang directly
- **Absolute peak performance**: evaluate a dedicated engine on your workload
- **Simple use cases**: transformers library is simpler for prototypes

---

## 🗺️ Roadmap

See [ROADMAP.md](ROADMAP.md) for implementation and verification milestones.

---

## 🤝 Contributing

We welcome contributions! Here's how to get started:

1. **Fork the repository**
2. **Create a feature branch**: `git checkout -b feature/amazing-feature`
3. **Make your changes** and add tests
4. **Run tests**: `pytest tests/ -v`
5. **Commit**: `git commit -m "feat: add amazing feature"`
6. **Push**: `git push origin feature/amazing-feature`
7. **Open a Pull Request**

### Development Setup

```bash
# Install development dependencies
pip install -e ".[dev]"

# Run linters
ruff check routeinfra/
mypy routeinfra/

# Format code
ruff format routeinfra/
```

---

## 📊 Project Status

An open-source research platform. Check the evidence for your own model,
runtime and hardware before deployment.

---

## 📄 License

Apache License 2.0 - See [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgments

RouteInfra builds on ideas from:

- **vLLM**: PagedAttention, continuous batching
- **SGLang**: RadixAttention, structured generation
- **Mooncake**: KV cache transfer protocols
- **HuggingFace Transformers**: Model APIs

---

## 📞 Getting Help

- **Issues**: GitHub Issues (link TBD)
- **Documentation**: Start with [QUICKSTART.md](QUICKSTART.md)
- **Performance**: See [BENCHMARK.md](BENCHMARK.md)
- **Integration**: See [docs/EXTERNAL_ENGINE_INTEGRATION.md](docs/EXTERNAL_ENGINE_INTEGRATION.md)

---

## 🌟 Star History

If you find RouteInfra useful, please consider giving us a star ⭐ on GitHub!

---

**Version**: 0.2.0  
**Status**: Production Ready ✅  
**Next Milestone**: v0.3.0 Scale & Advanced Features (2026-12-15)

---

Made with ❤️ by the RouteInfra team
