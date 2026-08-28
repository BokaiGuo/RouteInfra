# SPDX-License-Identifier: Apache-2.0
"""Tests for the FusionInfer research-framework mainline."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from routeinfra.core.data import InferenceRequest
from routeinfra.core.engines.base import EngineRunConfig
from routeinfra.core.presets import merge_preset_extra, resolve_framework_selection
from routeinfra.core.engines.fusion_infer import FusionInferEngine
from routeinfra.fusion_infer.engine import FusionEngine, FusionEngineConfig
from routeinfra.native.pipeline.prefill_decode import PrefillDecodeEngine


class DummyTokenizer:
    eos_token_id = 0
    pad_token_id = 0

    def __call__(self, text, return_tensors="pt", padding=False, truncation=False, add_special_tokens=False):
        if isinstance(text, list):
            rows = [self._encode(item) for item in text]
            width = max(len(row) for row in rows)
            padded = [row + [self.pad_token_id] * (width - len(row)) for row in rows]
            attention = [[1] * len(row) + [0] * (width - len(row)) for row in rows]
            if return_tensors == "pt":
                return {
                    "input_ids": torch.tensor(padded, dtype=torch.long),
                    "attention_mask": torch.tensor(attention, dtype=torch.long),
                }
            return {"input_ids": padded, "attention_mask": attention}

        ids = self._encode(text)
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}

    def decode(self, token_ids, skip_special_tokens=True):
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        return " ".join(str(token_id) for token_id in token_ids if token_id != self.pad_token_id)

    def _encode(self, text: str) -> list[int]:
        words = [item for item in text.split() if item]
        if not words:
            return [1]
        return [idx + 1 for idx, _ in enumerate(words)]


class DummyModel:
    def __init__(self) -> None:
        self.config = SimpleNamespace(
            num_hidden_layers=2,
            num_attention_heads=2,
            hidden_size=8,
        )

    def __call__(self, input_ids, use_cache=True, past_key_values=None, attention_mask=None):
        batch_size, seq_len = input_ids.shape
        prev_len = 0
        if past_key_values:
            prev_len = past_key_values[0][0].shape[2]
        total_len = prev_len + seq_len
        vocab_size = 4
        logits = torch.zeros(batch_size, seq_len, vocab_size, dtype=torch.float32, device=input_ids.device)
        logits[:, :, 1] = 10.0
        past = []
        num_heads = self.config.num_attention_heads
        head_dim = self.config.hidden_size // num_heads
        for _ in range(self.config.num_hidden_layers):
            k = torch.zeros(batch_size, num_heads, total_len, head_dim, dtype=torch.float32, device=input_ids.device)
            v = torch.zeros(batch_size, num_heads, total_len, head_dim, dtype=torch.float32, device=input_ids.device)
            past.append((k, v))
        return SimpleNamespace(logits=logits, past_key_values=tuple(past))


def test_resolve_framework_selection_maps_legacy_engines_to_presets():
    framework, preset = resolve_framework_selection("native_vllm")
    assert framework == "fusion_infer"
    assert preset == "native_vllm"

    extra = merge_preset_extra("research", {})
    assert extra["serving_mode"] == "continuous"
    assert extra["cache_policy"] == "local_paged"


def test_prefill_decode_engine_emits_request_metrics():
    engine = PrefillDecodeEngine(
        model=DummyModel(),
        tokenizer=DummyTokenizer(),
        device="cpu",
        max_prefill_tokens=32,
        max_decode_batch=4,
        num_blocks=32,
        block_size=4,
    )
    engine.add_request("req-0", "alpha beta gamma", max_new_tokens=3)
    engine.add_request("req-1", "alpha beta", max_new_tokens=2)

    results = engine.run_to_completion(max_rounds=32)
    metrics = engine.request_metrics()

    assert len(results) == 2
    assert len(metrics) == 2
    assert all(item.ttft_ms is not None for item in metrics)
    assert all(item.latency_ms >= 0 for item in metrics)
    assert all(item.admission_delay_ms >= 0 for item in metrics)
    assert all(item.run_latency_ms >= 0 for item in metrics)
    assert all(item.completion_tokens >= 1 for item in metrics)


def test_fusion_infer_prefers_continuous_batching_on_research_mainline():
    config = EngineRunConfig(
        engine="fusion_infer",
        model_path="dummy",
        batch_size=2,
        max_new_tokens=4,
        device="cpu",
        extra=merge_preset_extra("research", {"continuous_num_blocks": 32}),
    )
    engine = FusionInferEngine(config)
    engine._engine = FusionEngine(
        config=FusionEngineConfig(device="cpu", use_amp=False),
        tokenizer=DummyTokenizer(),
        model=DummyModel(),
        kvstore=None,
    )

    requests = [
        InferenceRequest(prompt="alpha beta gamma", input_len=3, output_len=4, request_id="req-0"),
        InferenceRequest(prompt="alpha beta", input_len=2, output_len=3, request_id="req-1"),
    ]
    result = engine.generate(requests)

    assert result.metadata["execution_mode"] == "continuous_batching"
    assert result.metadata["cache_policy"] == "local_paged"
    assert len(result.request_metrics) == 2
    assert len(result.outputs) == 2


def test_fusion_infer_setup_fails_fast_when_tokenizer_load_fails(monkeypatch):
    config = EngineRunConfig(
        engine="fusion_infer",
        model_path="broken-model",
        batch_size=1,
        max_new_tokens=4,
        device="cpu",
        extra=merge_preset_extra("research", {}),
    )
    engine = FusionInferEngine(config)

    def _boom(*args, **kwargs):
        raise OSError("missing tokenizer files")

    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", _boom)

    with pytest.raises(RuntimeError, match="Tokenizer 加载失败"):
        engine.setup()


def test_fusion_infer_requires_remote_kv_model_config_for_real_endpoint():
    config = EngineRunConfig(
        engine="fusion_infer",
        model_path="dummy",
        batch_size=1,
        max_new_tokens=4,
        device="cpu",
        extra=merge_preset_extra(
            "remote_hybrid",
            {
                "remote_kv_endpoint": "http://127.0.0.1:8080",
            },
        ),
    )
    engine = FusionInferEngine(config)
    engine.tokenizer = DummyTokenizer()

    with pytest.raises(RuntimeError, match="remote_kv_model_config"):
        engine.load_model()


def test_fusion_infer_propagates_dummy_result_metadata():
    config = EngineRunConfig(
        engine="fusion_infer",
        model_path="dummy",
        batch_size=1,
        max_new_tokens=4,
        device="cpu",
        extra=merge_preset_extra("local_inmemory", {"schedule_policy": "fifo"}),
    )
    engine = FusionInferEngine(config)
    engine._engine = FusionEngine(
        config=FusionEngineConfig(device="cpu", use_amp=False),
        tokenizer=None,
        model=None,
        kvstore=None,
    )

    result = engine.generate(
        [InferenceRequest(prompt="alpha beta", input_len=2, output_len=2, request_id="req-dummy")]
    )

    assert result.metadata["dummy_result"] is True
    assert "generate_baseline_missing_runtime" in result.metadata["dummy_result_reasons"]
