# SPDX-License-Identifier: Apache-2.0
"""Hybrid KV integration tests backed by the mock remote KV runtime."""

from __future__ import annotations

import time
from types import SimpleNamespace

import torch

from routeinfra.core.data import InferenceRequest
from routeinfra.core.engines.base import EngineRunConfig
from routeinfra.core.engines.fusion_infer import FusionInferEngine
from routeinfra.core.presets import merge_preset_extra
from routeinfra.fusion_infer.engine import FusionEngine, FusionEngineConfig
from routeinfra.fusion_infer.kv_controller import (
    HybridKVStoreAdapter,
    InMemoryKVCacheAdapter,
    MockRemoteKVService,
    RemoteKVAdapter,
    WaitPolicy,
    clear_mock_remote_kv_services,
    register_mock_remote_kv_service,
)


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
        return " ".join(str(item) for item in token_ids if item != self.pad_token_id)

    def _encode(self, text: str) -> list[int]:
        words = [item for item in text.split() if item]
        return [idx + 1 for idx, _ in enumerate(words)] or [1]


class DummyModel:
    def __init__(self) -> None:
        self.config = SimpleNamespace(
            num_hidden_layers=2,
            num_attention_heads=2,
            hidden_size=8,
        )

    def __call__(self, input_ids, use_cache=True, past_key_values=None, attention_mask=None):
        del use_cache, attention_mask
        batch_size, seq_len = input_ids.shape
        prev_len = past_key_values[0][0].shape[2] if past_key_values else 0
        total_len = prev_len + seq_len
        logits = torch.zeros(batch_size, seq_len, 4, dtype=torch.float32, device=input_ids.device)
        logits[:, :, 1] = 10.0
        num_heads = self.config.num_attention_heads
        head_dim = self.config.hidden_size // num_heads
        past = []
        for _ in range(self.config.num_hidden_layers):
            k = torch.zeros(batch_size, num_heads, total_len, head_dim, dtype=torch.float32, device=input_ids.device)
            v = torch.zeros(batch_size, num_heads, total_len, head_dim, dtype=torch.float32, device=input_ids.device)
            past.append((k, v))
        return SimpleNamespace(logits=logits, past_key_values=tuple(past))


def setup_function() -> None:
    clear_mock_remote_kv_services()


def teardown_function() -> None:
    clear_mock_remote_kv_services()


def _build_mock_remote_service(name: str) -> MockRemoteKVService:
    service = MockRemoteKVService(
        name,
        num_layers=2,
        num_kv_heads=2,
        head_dim=4,
        device="cpu",
    )
    register_mock_remote_kv_service(name, service)
    return service


def _build_hybrid_runtime(service_name: str) -> tuple[FusionEngine, MockRemoteKVService]:
    service = _build_mock_remote_service(service_name)
    remote = RemoteKVAdapter(
        endpoint=f"mock://{service_name}",
        stub_mode=False,
        model_config={
            "num_layers": 2,
            "num_kv_heads": 2,
            "head_size": 4,
            "device": "cpu",
        },
    )
    local = InMemoryKVCacheAdapter()
    hybrid = HybridKVStoreAdapter(remote, local, use_put_back=True)
    engine = FusionEngine(
        config=FusionEngineConfig(device="cpu", use_amp=False, prefetch_min_tokens=2),
        tokenizer=DummyTokenizer(),
        model=DummyModel(),
        kvstore=hybrid,
    )
    return engine, service


def test_remote_kv_adapter_supports_mock_endpoint_and_effective_len():
    service = _build_mock_remote_service("adapter-effective")
    service.configure_prefix("scope-a", [1, 2, 3, 4], matched_len=4, effective_len=3)

    adapter = RemoteKVAdapter(
        endpoint="mock://adapter-effective",
        stub_mode=False,
        model_config={
            "num_layers": 2,
            "num_kv_heads": 2,
            "head_size": 4,
            "device": "cpu",
        },
    )

    plan = adapter.match("scope-a", [1, 2, 3, 4, 5])
    assert plan.matched_len == 4
    handle = adapter.prefetch(plan)
    wait_result = adapter.wait(handle, WaitPolicy.TIMEOUT, deadline_ts=time.time() + 1.0)
    assert wait_result.ready
    assert wait_result.effective_len == 3
    assert not wait_result.timed_out

    pkv = adapter.get_past_key_values(plan)
    assert pkv is not None
    assert len(pkv) == 2
    for k, v in pkv:
        assert k.shape == (1, 2, 3, 4)
        assert v.shape == (1, 2, 3, 4)


def test_hybrid_contract_supports_put_back_timeout_fallback_and_second_hit():
    prompt = "alpha beta gamma delta epsilon zeta"
    sampling = {"max_tokens": 3, "temperature": 0.0, "top_p": 1.0}
    engine, service = _build_hybrid_runtime("hybrid-contract")
    prefix_ids = [1, 2, 3, 4]

    service.configure_prefix("default", prefix_ids, matched_len=4, effective_len=4)
    first = engine.generate(prompt, sampling, scope="default")
    assert first.metadata["kv_matched_tokens"] == 4
    assert first.metadata["kv_effective_cache_hit_tokens"] == 4
    assert first.metadata["kv_prefetch_attempted"] is True
    assert first.metadata["kv_prefetch_timeout"] is False
    first_stats = service.snapshot_stats()
    assert first_stats["prefetch_calls"] == 1
    assert first_stats["get_past_key_values_calls"] == 1

    service.configure_prefix(
        "default",
        prefix_ids,
        matched_len=4,
        ready=False,
        effective_len=0,
        timed_out=True,
    )
    second = engine.generate(prompt, sampling, scope="default")
    assert second.metadata["kv_matched_tokens"] == 4
    assert second.metadata["kv_effective_cache_hit_tokens"] == 4
    assert second.metadata["kv_prefetch_attempted"] is True
    assert second.metadata["kv_prefetch_timeout"] is True

    before_third = service.snapshot_stats()
    service.configure_prefix("default", prefix_ids, matched_len=0)
    third = engine.generate(prompt, sampling, scope="default")
    after_third = service.snapshot_stats()
    assert third.metadata["kv_matched_tokens"] == 4
    assert third.metadata["kv_effective_cache_hit_tokens"] == 4
    assert third.metadata["kv_prefetch_attempted"] is False
    assert third.metadata["kv_prefetch_timeout"] is False
    assert after_third["prefetch_calls"] == before_third["prefetch_calls"]
    assert after_third["get_past_key_values_calls"] == before_third["get_past_key_values_calls"]


def test_fusion_infer_hybrid_runtime_reports_mock_remote_fallback_metrics():
    service_name = "hybrid-runtime-metrics"
    prompt = "alpha beta gamma delta epsilon zeta"
    prefix_ids = [1, 2, 3, 4]

    config = EngineRunConfig(
        engine="fusion_infer",
        model_path="dummy",
        batch_size=1,
        max_new_tokens=3,
        device="cpu",
        extra=merge_preset_extra(
            "remote_hybrid",
            {
                "remote_kv_endpoint": f"mock://{service_name}",
                "remote_kv_model_config": {
                    "num_layers": 2,
                    "num_kv_heads": 2,
                    "head_size": 4,
                    "device": "cpu",
                },
                "hybrid_max_queue_size": 4,
                "schedule_policy": "fifo",
            },
        ),
    )
    engine = FusionInferEngine(config)
    service = _build_mock_remote_service(service_name)

    remote = RemoteKVAdapter(
        endpoint=f"mock://{service_name}",
        stub_mode=False,
        model_config={
            "num_layers": 2,
            "num_kv_heads": 2,
            "head_size": 4,
            "device": "cpu",
        },
    )
    local = InMemoryKVCacheAdapter()
    hybrid = HybridKVStoreAdapter(remote, local, use_put_back=True)
    engine._engine = FusionEngine(
        config=FusionEngineConfig(device="cpu", use_amp=False, prefetch_min_tokens=2),
        tokenizer=DummyTokenizer(),
        model=DummyModel(),
        kvstore=hybrid,
    )

    service.configure_prefix("default", prefix_ids, matched_len=4, effective_len=4)
    first = engine.generate(
        [InferenceRequest(prompt=prompt, input_len=6, output_len=3, request_id="req-hybrid-0")]
    )
    assert first.request_metrics[0].matched_tokens == 4
    assert first.request_metrics[0].effective_cache_hit_tokens == 4
    assert first.request_metrics[0].prefetch_timeout is False

    service.configure_prefix(
        "default",
        prefix_ids,
        matched_len=4,
        ready=False,
        effective_len=0,
        timed_out=True,
    )
    second = engine.generate(
        [InferenceRequest(prompt=prompt, input_len=6, output_len=3, request_id="req-hybrid-1")]
    )
    metric = second.request_metrics[0]
    assert second.metadata["execution_mode"] == "hybrid_serving_runtime"
    assert metric.scheduler_state == "finished"
    assert metric.matched_tokens == 4
    assert metric.effective_cache_hit_tokens == 4
    assert metric.prefetch_attempted is True
    assert metric.prefetch_timeout is True
