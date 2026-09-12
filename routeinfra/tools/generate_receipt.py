# SPDX-License-Identifier: Apache-2.0
"""
Capability Receipt 生成工具

为外部引擎（vLLM、SGLang、Ollama）生成能力证据，支持 RouteInfra 的证据驱动路由。
这是 RouteInfra 核心价值的关键组件：能力必须验证，不能只声明。
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from routeinfra.adapters.runtime import (
    ManagedRuntimeAdapter,
    VLLMRuntimeAdapter,
    SGLangRuntimeAdapter,
)
from routeinfra.contracts import CapabilityReceipt, CapabilityState
from routeinfra.plugins.device import discover_device_capability


class ReceiptGenerationError(Exception):
    """能力证据生成失败。"""
    def __init__(self, message: str, stage: str = "unknown", cause: Optional[Exception] = None):
        super().__init__(message)
        self.stage = stage
        self.cause = cause

    def __str__(self):
        msg = f"[{self.stage}] {super().__str__()}"
        if self.cause:
            msg += f" (caused by: {type(self.cause).__name__}: {self.cause})"
        return msg


@dataclass
class ReceiptGenerationConfig:
    """Receipt 生成配置。"""
    engine: str  # vllm, sglang, ollama, fusion_infer
    model_id: str  # HuggingFace model ID
    device: str  # cuda:0, cpu, etc.
    port: int = 8000
    timeout_s: int = 120
    smoke_test_prompt: str = "Hello, world!"
    smoke_test_max_tokens: int = 10


@dataclass
class EnginePerformanceMetrics:
    """引擎性能指标。"""
    throughput_tokens_per_s: Optional[float] = None
    ttft_ms: Optional[float] = None  # Time to First Token
    tpot_ms: Optional[float] = None  # Time Per Output Token
    memory_allocated_mb: Optional[float] = None
    memory_reserved_mb: Optional[float] = None


def generate_capability_receipt(
    config: ReceiptGenerationConfig,
) -> CapabilityReceipt:
    """
    为指定引擎生成 Capability Receipt。

    遵循完整的生命周期验证流程：
    1. Probe: 检查引擎可执行性
    2. Process Start: 启动引擎进程
    3. Readiness Check: 验证 API 就绪
    4. Smoke Test: 真实生成验证
    5. Performance Measurement: 性能基准测试

    Args:
        config: Receipt 生成配置

    Returns:
        CapabilityReceipt: 验证后的能力证据

    Raises:
        ReceiptGenerationError: 任何阶段失败
    """
    evidence = {
        "config": asdict(config),
        "timestamp": time.time(),
        "lifecycle": {},
    }

    try:
        # 验证配置
        _validate_config(config)
        # Step 1: 检查设备能力
        try:
            device_capability = discover_device_capability(config.device)
            evidence["device"] = {
                "device_type": device_capability.device_type,
                "device_index": device_capability.device_index,
                "total_memory_mb": device_capability.total_memory_mb,
                "driver_version": device_capability.driver_version,
            }
        except Exception as e:
            raise ReceiptGenerationError(
                f"Device discovery failed for {config.device}",
                stage="device_probe",
                cause=e
            )

        # Step 2: 创建 Runtime Adapter
        try:
            adapter = _create_adapter(config)
        except Exception as e:
            raise ReceiptGenerationError(
                f"Failed to create adapter for engine {config.engine}",
                stage="adapter_creation",
                cause=e
            )

        # Step 3: Probe 可执行性
        probe_start = time.time()
        try:
            if not adapter.probe():
                raise ReceiptGenerationError(
                    f"Probe failed: {config.engine} not executable",
                    stage="probe"
                )
            evidence["lifecycle"]["probe"] = {
                "status": "passed",
                "duration_s": time.time() - probe_start,
            }
        except ReceiptGenerationError:
            raise
        except Exception as e:
            raise ReceiptGenerationError(
                f"Probe execution failed: {e}",
                stage="probe",
                cause=e
            )

        # Step 4: 启动进程
        start_process_begin = time.time()
        try:
            process = adapter.start_process(
                model_path=config.model_id,
                config={"port": config.port, "dtype": "auto"},
            )
            if process is None:
                raise ReceiptGenerationError(
                    "Failed to start engine process",
                    stage="process_start"
                )

            evidence["lifecycle"]["process_start"] = {
                "status": "passed",
                "duration_s": time.time() - start_process_begin,
                "pid": process.pid,
            }
        except ReceiptGenerationError:
            raise
        except Exception as e:
            raise ReceiptGenerationError(
                f"Process start failed: {e}",
                stage="process_start",
                cause=e
            )

        try:
            # Step 5: Readiness Check
            ready_start = time.time()
            base_url = f"http://localhost:{config.port}"
            try:
                if not adapter.check_readiness(
                    base_url=base_url,
                    timeout_s=config.timeout_s
                ):
                    raise ReceiptGenerationError(
                        "Readiness check failed",
                        stage="readiness_check"
                    )

                evidence["lifecycle"]["readiness_check"] = {
                    "status": "passed",
                    "duration_s": time.time() - ready_start,
                    "base_url": base_url,
                }
            except ReceiptGenerationError:
                raise
            except Exception as e:
                raise ReceiptGenerationError(
                    f"Readiness check execution failed: {e}",
                    stage="readiness_check",
                    cause=e
                )

            # Step 6: Smoke Test (真实生成)
            smoke_start = time.time()
            try:
                smoke_result = adapter.generate_smoke_test(
                    base_url=base_url,
                    model_id=config.model_id,
                    prompt=config.smoke_test_prompt,
                    max_tokens=config.smoke_test_max_tokens,
                )

                if not smoke_result.get("success"):
                    raise ReceiptGenerationError(
                        f"Smoke test failed: {smoke_result.get('error')}",
                        stage="smoke_test"
                    )

                smoke_duration = time.time() - smoke_start
                evidence["lifecycle"]["smoke_test"] = {
                    "status": "passed",
                    "duration_s": smoke_duration,
                    "prompt": config.smoke_test_prompt,
                    "response": smoke_result.get("response", ""),
                }
            except ReceiptGenerationError:
                raise
            except Exception as e:
                raise ReceiptGenerationError(
                    f"Smoke test execution failed: {e}",
                    stage="smoke_test",
                    cause=e
                )

            # Step 7: Performance Measurement
            try:
                perf_metrics = _measure_performance(
                    adapter, base_url, config.model_id
                )
                evidence["performance"] = asdict(perf_metrics)
            except Exception as e:
                # Performance measurement failure is non-critical
                evidence["performance"] = {
                    "error": str(e),
                    "warning": "Performance measurement failed but receipt is still valid"
                }

        finally:
            # 清理：终止进程
            if process:
                try:
                    process.terminate()
                    process.wait(timeout=10)
                except Exception as e:
                    # 强制终止
                    try:
                        process.kill()
                        process.wait(timeout=5)
                    except Exception as kill_error:
                        # 记录但不抛出异常，清理失败不应影响 receipt 生成
                        evidence["cleanup_warning"] = f"Process cleanup failed: {kill_error}"

        # Step 8: 计算证据哈希
        evidence_hash = _compute_evidence_hash(evidence)

        # Step 9: 构建 CapabilityReceipt - 使用正确的 API
        from routeinfra.contracts import ModelVariant, ExecutionProfile

        model = ModelVariant(
            variant_id=config.model_id.split('/')[-1] if '/' in config.model_id else config.model_id,
            model_id=config.model_id,
            revision="main",
            tokenizer_digest=evidence_hash[:16],
            weight_digest=evidence_hash[16:32],
            architecture="unknown",
            dtype="auto",
        )

        profile = ExecutionProfile(
            profile_id=f"{config.engine}-{config.device}",
            engine=config.engine,
            backend=config.engine,
            device_kind=config.device.split(':')[0],
            options={"port": config.port},
        )

        receipt = CapabilityReceipt.create(
            node_id=f"{config.engine}@{config.device}",
            state=CapabilityState.VERIFIED,
            runtime_version=config.engine,
            runtime_fingerprint=evidence_hash[:16],
            device_fingerprint=config.device,
            model=model,
            profile=profile,
            checks={
                "load": True,
                "generate": True,
                "probe": True,
            },
            metrics={
                "smoke_duration_s": evidence["lifecycle"]["smoke_test"]["duration_s"],
                "throughput_tokens_per_s": perf_metrics.throughput_tokens_per_s or 0.0,
            },
        )

        return receipt

    except Exception as e:
        # 失败时返回 unavailable receipt
        evidence["lifecycle"]["error"] = str(e)
        evidence_hash = _compute_evidence_hash(evidence)

        from routeinfra.contracts import FailureCode

        receipt = CapabilityReceipt.create(
            node_id=f"{config.engine}@{config.device}",
            state=CapabilityState.UNAVAILABLE,
            runtime_version=config.engine,
            runtime_fingerprint=evidence_hash[:16],
            device_fingerprint=config.device,
            model=None,
            profile=None,
            checks={
                "load": False,
                "generate": False,
            },
            failure_code=FailureCode.RUNTIME_UNHEALTHY,
            failure_detail=str(e),
        )

        return receipt


def _create_adapter(config: ReceiptGenerationConfig) -> ManagedRuntimeAdapter:
    """根据引擎类型创建对应的 Runtime Adapter。"""
    if config.engine == "vllm":
        return VLLMRuntimeAdapter()
    elif config.engine == "sglang":
        return SGLangRuntimeAdapter()
    else:
        raise ReceiptGenerationError(
            f"Unsupported engine: {config.engine}. "
            f"Supported: vllm, sglang"
        )


def _measure_performance(
    adapter: ManagedRuntimeAdapter,
    base_url: str,
    model_id: str,
) -> EnginePerformanceMetrics:
    """测量引擎性能指标。"""
    # 简单的性能测试：生成 100 个 token
    prompt = "Please write a short story about artificial intelligence."
    max_tokens = 100

    start = time.time()
    result = adapter.generate_smoke_test(
        base_url=base_url,
        model_id=model_id,
        prompt=prompt,
        max_tokens=max_tokens,
    )
    duration = time.time() - start

    if not result.get("success"):
        return EnginePerformanceMetrics()

    # 估算吞吐量
    response_text = result.get("response", "")
    # 粗略估算生成的 token 数（按空格分词）
    approx_tokens = len(response_text.split())
    throughput = approx_tokens / duration if duration > 0 else None

    return EnginePerformanceMetrics(
        throughput_tokens_per_s=throughput,
        ttft_ms=None,  # 需要更详细的 instrumentation
        tpot_ms=None,
    )


def _compute_evidence_hash(evidence: Dict[str, Any]) -> str:
    """计算证据的 SHA256 哈希值，用于完整性验证。"""
    # 确保稳定的序列化顺序
    evidence_json = json.dumps(evidence, sort_keys=True)
    return hashlib.sha256(evidence_json.encode()).hexdigest()


def _validate_config(config: ReceiptGenerationConfig) -> None:
    """验证配置参数的合法性。"""
    # 验证引擎
    supported_engines = {"vllm", "sglang", "ollama", "fusion_infer"}
    if config.engine not in supported_engines:
        raise ReceiptGenerationError(
            f"Unsupported engine: {config.engine}. Supported: {supported_engines}",
            stage="config_validation"
        )

    # 验证设备
    if not config.device:
        raise ReceiptGenerationError(
            "Device cannot be empty",
            stage="config_validation"
        )

    # 验证设备格式
    valid_device_prefixes = ("cuda:", "cpu", "mps")
    if not any(config.device.startswith(prefix) for prefix in valid_device_prefixes):
        raise ReceiptGenerationError(
            f"Invalid device format: {config.device}. Expected: cuda:X, cpu, or mps",
            stage="config_validation"
        )

    # 验证模型 ID
    if not config.model_id:
        raise ReceiptGenerationError(
            "Model ID cannot be empty",
            stage="config_validation"
        )

    # 验证端口
    if not (1024 <= config.port <= 65535):
        raise ReceiptGenerationError(
            f"Invalid port: {config.port}. Must be between 1024 and 65535",
            stage="config_validation"
        )

    # 验证超时
    if config.timeout_s <= 0:
        raise ReceiptGenerationError(
            f"Invalid timeout: {config.timeout_s}. Must be positive",
            stage="config_validation"
        )

    # 验证 max_tokens
    if config.smoke_test_max_tokens <= 0:
        raise ReceiptGenerationError(
            f"Invalid smoke_test_max_tokens: {config.smoke_test_max_tokens}. Must be positive",
            stage="config_validation"
        )


def save_receipt_to_file(receipt: CapabilityReceipt, output_path: str) -> None:
    """保存 receipt 到 JSON 文件。"""
    receipt_dict = receipt.to_dict()

    with open(output_path, "w") as f:
        json.dump(receipt_dict, f, indent=2)
