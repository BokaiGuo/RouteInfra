# SPDX-License-Identifier: Apache-2.0
"""Tests for receipt matrix generation script."""

import json
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from routeinfra.contracts import CapabilityState, CapabilityReceipt, FailureCode
from scripts.generate_receipt_matrix import (
    generate_matrix,
    generate_receipt_safe,
    print_summary,
)


class TestMatrixGeneration:
    def test_generate_matrix_single_config(self):
        configs = generate_matrix(
            engines=["vllm"],
            models=["model-a"],
            devices=["cuda:0"],
            port_start=8000,
        )

        assert len(configs) == 1
        assert configs[0].engine == "vllm"
        assert configs[0].model_id == "model-a"
        assert configs[0].device == "cuda:0"
        assert configs[0].port == 8000

    def test_generate_matrix_multiple_configs(self):
        configs = generate_matrix(
            engines=["vllm", "sglang"],
            models=["model-a", "model-b"],
            devices=["cuda:0", "cpu"],
            port_start=8000,
        )

        # 2 engines × 2 models × 2 devices = 8 configs
        assert len(configs) == 8

        # Check port allocation is sequential
        ports = [c.port for c in configs]
        assert ports == list(range(8000, 8008))

        # Check all combinations exist
        engines = {c.engine for c in configs}
        models = {c.model_id for c in configs}
        devices = {c.device for c in configs}

        assert engines == {"vllm", "sglang"}
        assert models == {"model-a", "model-b"}
        assert devices == {"cuda:0", "cpu"}

    def test_generate_matrix_custom_port_start(self):
        configs = generate_matrix(
            engines=["vllm"],
            models=["model-a"],
            devices=["cuda:0", "cuda:1"],
            port_start=9000,
        )

        assert configs[0].port == 9000
        assert configs[1].port == 9001


class TestReceiptGenerationSafe:
    @pytest.fixture
    def temp_output_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    @pytest.fixture
    def mock_logger(self):
        return Mock()

    def test_generate_receipt_safe_success(self, temp_output_dir, mock_logger):
        from routeinfra.tools.generate_receipt import ReceiptGenerationConfig
        from routeinfra.contracts import ModelVariant, ExecutionProfile

        config = ReceiptGenerationConfig(
            engine="vllm",
            model_id="Qwen/Qwen2.5-1.5B",
            device="cuda:0",
            port=8000,
        )

        # Mock successful receipt generation
        mock_receipt = CapabilityReceipt.create(
            node_id="test-node",
            state=CapabilityState.VERIFIED,
            runtime_version="0.1.0",
            runtime_fingerprint="test-runtime",
            device_fingerprint="test-device",
            model=ModelVariant(
                variant_id="qwen2.5-1.5b-fp16",
                model_id="qwen2.5-1.5b",
                revision="main",
                tokenizer_digest="abc123",
                weight_digest="def456",
                architecture="qwen2",
                dtype="fp16",
            ),
            profile=ExecutionProfile(
                profile_id="vllm-cuda-default",
                engine="vllm",
                backend="cuda",
                device_kind="gpu",
            ),
            checks={"probe": True, "load": True, "generate": True},
            metrics={"throughput_tokens_per_s": 1500.0},
        )

        with patch("scripts.generate_receipt_matrix.generate_capability_receipt", return_value=mock_receipt):
            with patch("scripts.generate_receipt_matrix.save_receipt_to_file"):
                result = generate_receipt_safe(config, temp_output_dir, mock_logger)

        assert result["success"] is True
        assert result["state"] == "verified"
        assert result["config"]["engine"] == "vllm"
        assert result["throughput_tokens_per_s"] == 1500.0
        assert "Qwen_Qwen2_5-1_5B" in result["receipt_path"]
        assert "cuda_0" in result["receipt_path"]

    def test_generate_receipt_safe_unavailable(self, temp_output_dir, mock_logger):
        from routeinfra.tools.generate_receipt import ReceiptGenerationConfig

        config = ReceiptGenerationConfig(
            engine="sglang",
            model_id="model-test",
            device="cpu",
            port=8001,
        )

        # Mock unavailable receipt
        mock_receipt = CapabilityReceipt.create(
            node_id="test-node",
            state=CapabilityState.UNAVAILABLE,
            runtime_version="0.1.0",
            runtime_fingerprint="test-runtime",
            device_fingerprint="test-device",
            model=None,
            profile=None,
            checks={"probe": True, "load": False},
            failure_code=FailureCode.INSUFFICIENT_MEMORY,
            failure_detail="Out of memory during model load",
        )

        with patch("scripts.generate_receipt_matrix.generate_capability_receipt", return_value=mock_receipt):
            with patch("scripts.generate_receipt_matrix.save_receipt_to_file"):
                result = generate_receipt_safe(config, temp_output_dir, mock_logger)

        assert result["success"] is False
        assert result["state"] == "unavailable"
        assert result["failure_code"] == "insufficient_memory"
        assert "Out of memory" in result["failure_detail"]

    def test_generate_receipt_safe_exception(self, temp_output_dir, mock_logger):
        from routeinfra.tools.generate_receipt import ReceiptGenerationConfig

        config = ReceiptGenerationConfig(
            engine="vllm",
            model_id="model-test",
            device="cuda:0",
            port=8002,
        )

        # Mock exception during generation
        with patch("scripts.generate_receipt_matrix.generate_capability_receipt", side_effect=RuntimeError("Test error")):
            result = generate_receipt_safe(config, temp_output_dir, mock_logger)

        assert result["success"] is False
        assert "error" in result
        assert "Test error" in result["error"]

    def test_filename_generation(self, temp_output_dir, mock_logger):
        from routeinfra.tools.generate_receipt import ReceiptGenerationConfig
        from routeinfra.contracts import ModelVariant, ExecutionProfile

        config = ReceiptGenerationConfig(
            engine="vllm",
            model_id="Qwen/Qwen2.5-7B-Instruct",
            device="cuda:1",
            port=8000,
        )

        mock_receipt = CapabilityReceipt.create(
            node_id="test-node",
            state=CapabilityState.VERIFIED,
            runtime_version="0.1.0",
            runtime_fingerprint="test-runtime",
            device_fingerprint="test",
            model=ModelVariant(
                variant_id="qwen2.5-7b-fp16",
                model_id="qwen2.5-7b",
                revision="main",
                tokenizer_digest="abc123",
                weight_digest="def456",
                architecture="qwen2",
                dtype="fp16",
            ),
            profile=ExecutionProfile(
                profile_id="vllm-cuda-default",
                engine="vllm",
                backend="cuda",
                device_kind="gpu",
            ),
            checks={"probe": True, "load": True, "generate": True},
        )

        with patch("scripts.generate_receipt_matrix.generate_capability_receipt", return_value=mock_receipt):
            with patch("scripts.generate_receipt_matrix.save_receipt_to_file"):
                result = generate_receipt_safe(config, temp_output_dir, mock_logger)

        # Check filename sanitization
        expected_filename = "vllm_Qwen_Qwen2_5-7B-Instruct_cuda_1.json"
        assert expected_filename in result["receipt_path"]


class TestPrintSummary:
    def test_print_summary_all_success(self, capsys):
        results = [
            {
                "success": True,
                "config": {"engine": "vllm", "model_id": "model-a", "device": "cuda:0"},
                "throughput_tokens_per_s": 1500.0,
            },
            {
                "success": True,
                "config": {"engine": "sglang", "model_id": "model-b", "device": "cuda:1"},
                "throughput_tokens_per_s": 1800.0,
            },
        ]

        logger = Mock()
        print_summary(results, logger)

        captured = capsys.readouterr()
        assert "Total configurations: 2" in captured.out
        assert "✅ Verified: 2" in captured.out
        assert "❌ Unavailable: 0" in captured.out
        assert "Throughput: 1500.0 tokens/s" in captured.out

    def test_print_summary_mixed_results(self, capsys):
        results = [
            {
                "success": True,
                "config": {"engine": "vllm", "model_id": "model-a", "device": "cuda:0"},
            },
            {
                "success": False,
                "state": "unavailable",
                "config": {"engine": "sglang", "model_id": "model-b", "device": "cpu"},
                "failure_detail": "CPU not supported",
            },
            {
                "success": False,
                "error": "Connection timeout",
                "config": {"engine": "vllm", "model_id": "model-c", "device": "cuda:1"},
            },
        ]

        logger = Mock()
        print_summary(results, logger)

        captured = capsys.readouterr()
        assert "Total configurations: 3" in captured.out
        assert "✅ Verified: 1" in captured.out
        assert "❌ Unavailable: 1" in captured.out
        assert "💥 Errors: 1" in captured.out
        assert "CPU not supported" in captured.out
        assert "Connection timeout" in captured.out

    def test_print_summary_no_results(self, capsys):
        results = []

        logger = Mock()
        print_summary(results, logger)

        captured = capsys.readouterr()
        assert "Total configurations: 0" in captured.out
