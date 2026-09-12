# SPDX-License-Identifier: Apache-2.0
"""
测试 Capability Receipt 生成工具
"""

import json
import pytest
from pathlib import Path

from routeinfra.tools.generate_receipt import (
    ReceiptGenerationConfig,
    generate_capability_receipt,
    save_receipt_to_file,
    ReceiptGenerationError,
)
from routeinfra.contracts import CapabilityState


def test_receipt_generation_config_creation():
    """测试 ReceiptGenerationConfig 创建。"""
    config = ReceiptGenerationConfig(
        engine="vllm",
        model_id="Qwen/Qwen2.5-1.5B-Instruct",
        device="cuda:0",
        port=8000,
    )

    assert config.engine == "vllm"
    assert config.model_id == "Qwen/Qwen2.5-1.5B-Instruct"
    assert config.device == "cuda:0"
    assert config.port == 8000


def test_receipt_generation_fails_for_unavailable_engine():
    """测试不可用引擎返回 UNAVAILABLE receipt。"""
    config = ReceiptGenerationConfig(
        engine="vllm",
        model_id="nonexistent/model",
        device="cuda:0",
        port=9999,
        timeout_s=5,  # 短超时以加速测试
    )

    # generate_capability_receipt 应该捕获异常并返回 UNAVAILABLE receipt
    receipt = generate_capability_receipt(config)

    assert receipt.state == CapabilityState.UNAVAILABLE
    assert receipt.node_id == "vllm@cuda:0"
    assert receipt.failure_code is not None
    assert receipt.failure_detail


def test_save_receipt_to_file(tmp_path):
    """测试 receipt 保存到文件。"""
    from routeinfra.contracts import (
        CapabilityReceipt,
        CapabilityState,
        ModelVariant,
        ExecutionProfile,
    )

    model = ModelVariant(
        variant_id="test",
        model_id="test-model",
        revision="main",
        tokenizer_digest="tok123",
        weight_digest="weight123",
        architecture="llama",
        dtype="auto",
    )
    profile = ExecutionProfile(
        profile_id="test-profile",
        engine="test-engine",
        backend="pytorch",
        device_kind="cuda",
        options={},
    )

    receipt = CapabilityReceipt.create(
        node_id="test-node",
        state=CapabilityState.VERIFIED,
        runtime_version="1.0",
        runtime_fingerprint="abc123",
        device_fingerprint="cuda:0",
        model=model,
        profile=profile,
        checks={"load": True, "generate": True},
        metrics={"throughput": 100.0},
    )

    output_path = tmp_path / "test_receipt.json"
    save_receipt_to_file(receipt, str(output_path))

    assert output_path.exists()

    with open(output_path) as f:
        data = json.load(f)

    assert data["state"] == "verified"
    assert data["node_id"] == "test-node"
    assert data["runtime_fingerprint"] == "abc123"
    assert data["checks"]["load"] is True
    assert data["checks"]["generate"] is True


def test_receipt_contains_checks():
    """测试 receipt 包含必要的检查项。"""
    config = ReceiptGenerationConfig(
        engine="vllm",
        model_id="test-model",
        device="cpu",  # CPU 应该总是可用
        port=9998,
        timeout_s=5,
    )

    receipt = generate_capability_receipt(config)

    # 即使失败，也应该包含检查项
    assert receipt.checks is not None
    assert "load" in receipt.checks
    assert "generate" in receipt.checks


def test_invalid_engine_validation():
    """测试无效引擎配置验证。"""
    config = ReceiptGenerationConfig(
        engine="invalid_engine",
        model_id="test-model",
        device="cuda:0",
        port=8000,
    )

    receipt = generate_capability_receipt(config)

    # 应该返回 UNAVAILABLE，并包含错误信息
    assert receipt.state == CapabilityState.UNAVAILABLE
    assert "invalid_engine" in receipt.failure_detail.lower() or "unsupported" in receipt.failure_detail.lower()


def test_invalid_device_validation():
    """测试无效设备配置验证。"""
    config = ReceiptGenerationConfig(
        engine="vllm",
        model_id="test-model",
        device="invalid_device",
        port=8000,
    )

    receipt = generate_capability_receipt(config)

    # 应该返回 UNAVAILABLE
    assert receipt.state == CapabilityState.UNAVAILABLE
    assert receipt.failure_detail is not None


def test_invalid_port_validation():
    """测试无效端口配置验证。"""
    config = ReceiptGenerationConfig(
        engine="vllm",
        model_id="test-model",
        device="cuda:0",
        port=99999,  # 无效端口
    )

    receipt = generate_capability_receipt(config)

    # 应该返回 UNAVAILABLE
    assert receipt.state == CapabilityState.UNAVAILABLE


def test_empty_model_id_validation():
    """测试空模型 ID 验证。"""
    config = ReceiptGenerationConfig(
        engine="vllm",
        model_id="",
        device="cuda:0",
        port=8000,
    )

    receipt = generate_capability_receipt(config)

    # 应该返回 UNAVAILABLE
    assert receipt.state == CapabilityState.UNAVAILABLE


def test_negative_timeout_validation():
    """测试负数超时验证。"""
    config = ReceiptGenerationConfig(
        engine="vllm",
        model_id="test-model",
        device="cuda:0",
        port=8000,
        timeout_s=-10,
    )

    receipt = generate_capability_receipt(config)

    # 应该返回 UNAVAILABLE
    assert receipt.state == CapabilityState.UNAVAILABLE


def test_receipt_generation_error_with_stage():
    """测试 ReceiptGenerationError 包含阶段信息。"""
    error = ReceiptGenerationError(
        "Test error",
        stage="probe",
        cause=ValueError("underlying error")
    )

    error_str = str(error)
    assert "probe" in error_str
    assert "Test error" in error_str
    assert "ValueError" in error_str


def test_receipt_includes_performance_metrics_on_success():
    """测试成功时 receipt 包含性能指标（如果可用）。"""
    # 注意：这个测试依赖真实引擎，可能会失败
    # 仅验证数据结构
    config = ReceiptGenerationConfig(
        engine="vllm",
        model_id="test-model",
        device="cpu",
        port=9997,
        timeout_s=5,
    )

    receipt = generate_capability_receipt(config)

    # receipt 应该有 metrics 字段（即使是空的或失败的）
    assert receipt.metrics is not None


def test_receipt_generation_performance_timing():
    """测试 receipt 生成的性能计时。"""
    import time

    config = ReceiptGenerationConfig(
        engine="vllm",
        model_id="test-model",
        device="cpu",
        port=9996,
        timeout_s=5,
    )

    start_time = time.time()
    receipt = generate_capability_receipt(config)
    duration = time.time() - start_time

    # 验证生成时间在合理范围内（即使失败也应该快速返回）
    assert duration < 10.0, f"Receipt generation took too long: {duration}s"

    # 验证 receipt 包含时间戳
    assert receipt.issued_at is not None


def test_receipt_generation_timeout_respected():
    """测试超时时间被正确遵守。"""
    import time

    config = ReceiptGenerationConfig(
        engine="vllm",
        model_id="nonexistent-model",
        device="cpu",
        port=9995,
        timeout_s=3,  # 短超时
    )

    start_time = time.time()
    receipt = generate_capability_receipt(config)
    duration = time.time() - start_time

    # 生成应该在 timeout + 合理缓冲时间内完成
    assert duration < 8.0, f"Receipt generation exceeded timeout buffer: {duration}s"

    # 失败的 receipt 应该标记为 UNAVAILABLE
    assert receipt.state == CapabilityState.UNAVAILABLE


def test_multiple_receipt_generation_performance():
    """测试并行生成多个 receipt 的性能。"""
    import time
    from concurrent.futures import ThreadPoolExecutor

    configs = [
        ReceiptGenerationConfig(
            engine="vllm",
            model_id=f"test-model-{i}",
            device="cpu",
            port=9990 + i,
            timeout_s=5,
        )
        for i in range(3)
    ]

    start_time = time.time()

    with ThreadPoolExecutor(max_workers=3) as executor:
        receipts = list(executor.map(generate_capability_receipt, configs))

    duration = time.time() - start_time

    # 并行生成应该比串行快
    # 3个 receipt，每个最多 10s，串行需要 30s，并行应该 < 15s
    assert duration < 15.0, f"Parallel generation took too long: {duration}s"

    # 验证所有 receipt 都生成了
    assert len(receipts) == 3
    for receipt in receipts:
        assert receipt is not None
        assert receipt.metrics is not None


def test_performance_metrics_structure():
    """测试性能指标的结构。"""
    config = ReceiptGenerationConfig(
        engine="vllm",
        model_id="test-model",
        device="cpu",
        port=9989,
        timeout_s=5,
    )

    receipt = generate_capability_receipt(config)

    # 验证 metrics 字段存在
    assert receipt.metrics is not None

    # 如果是 UNAVAILABLE，metrics 可能为空或包含错误信息
    # 如果是 VERIFIED，应该包含性能数据
    if receipt.state == CapabilityState.VERIFIED:
        # 验证必需的性能指标存在
        assert "smoke_duration_s" in receipt.metrics
        assert "throughput_tokens_per_s" in receipt.metrics
