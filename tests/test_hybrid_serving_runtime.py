# SPDX-License-Identifier: Apache-2.0
"""Tests for hybrid serving runtime lifecycle semantics."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from routeinfra.core.data import InferenceRequest
from routeinfra.core.engines.base import EngineRunConfig
from routeinfra.core.engines.fusion_infer import FusionInferEngine
from routeinfra.core.presets import merge_preset_extra
from routeinfra.fusion_infer.engine import FusionEngine, FusionEngineConfig
from routeinfra.runtime import ServingQueueManager, ServingRequestState


class DummyTokenizer:
    eos_token_id = 0
    pad_token_id = 0

    def __call__(self, text, return_tensors="pt", padding=False, truncation=False, add_special_tokens=False):
        if isinstance(text, list):
            rows = [self._encode(item) for item in text]
            width = max(len(row) for row in rows)
            padded = [row + [self.pad_token_id] * (width - len(row)) for row in rows]
            return {"input_ids": torch.tensor(padded, dtype=torch.long)}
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

    def generate(
        self,
        input_ids,
        attention_mask=None,
        max_new_tokens=1,
        do_sample=False,
        temperature=1.0,
        top_p=1.0,
        use_cache=True,
    ):
        del attention_mask, do_sample, temperature, top_p, use_cache
        batch_size = input_ids.shape[0]
        generated = torch.ones(batch_size, max_new_tokens, dtype=input_ids.dtype, device=input_ids.device)
        return torch.cat([input_ids, generated], dim=1)

    def __call__(self, input_ids, use_cache=True, past_key_values=None, attention_mask=None):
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


def test_serving_queue_manager_handles_backpressure_and_cancel():
    queue = ServingQueueManager(max_queue_size=1)
    requests = [
        InferenceRequest(prompt="alpha", input_len=1, output_len=2, request_id="req-0"),
        InferenceRequest(
            prompt="beta",
            input_len=1,
            output_len=2,
            request_id="req-1",
            metadata={"cancel_requested": True},
        ),
        InferenceRequest(prompt="gamma", input_len=1, output_len=2, request_id="req-2"),
    ]
    queue.enqueue_many(requests, enqueue_ts=1.0)

    metrics = queue.metrics()
    assert len(metrics) == 3
    assert metrics[1].scheduler_state == ServingRequestState.CANCELLED.value
    assert metrics[1].scheduler_state_reason == "cancelled_before_admission"
    assert metrics[2].scheduler_state == ServingRequestState.REJECTED.value
    assert metrics[2].scheduler_state_reason == "backpressure_rejected"


def test_fusion_infer_hybrid_runtime_tracks_reject_cancel_timeout():
    config = EngineRunConfig(
        engine="fusion_infer",
        model_path="dummy",
        batch_size=1,
        max_new_tokens=3,
        device="cpu",
        extra=merge_preset_extra(
            "remote_hybrid",
            {
                "remote_kv_endpoint": "mock://kv",
                "hybrid_max_queue_size": 2,
                "schedule_policy": "fifo",
            },
        ),
    )
    engine = FusionInferEngine(config)
    engine._engine = FusionEngine(
        config=FusionEngineConfig(device="cpu", use_amp=False),
        tokenizer=DummyTokenizer(),
        model=DummyModel(),
        kvstore=None,
    )

    requests = [
        InferenceRequest(prompt="alpha beta", input_len=2, output_len=3, request_id="req-0"),
        InferenceRequest(
            prompt="cancel me",
            input_len=2,
            output_len=3,
            request_id="req-1",
            metadata={"cancel_requested": True},
        ),
        InferenceRequest(
            prompt="time out",
            input_len=2,
            output_len=3,
            request_id="req-2",
            timeout_s=0.0,
        ),
        InferenceRequest(prompt="overflow", input_len=1, output_len=2, request_id="req-3"),
    ]

    result = engine.generate(requests)
    by_id = {item.request_id: item for item in result.request_metrics}

    assert result.metadata["execution_mode"] == "hybrid_serving_runtime"
    assert result.metadata["rejected_requests"] == 1
    assert result.metadata["cancelled_requests"] == 1
    assert result.metadata["timed_out_requests"] == 1
    assert len(result.outputs) == 1
    assert by_id["req-1"].scheduler_state == ServingRequestState.CANCELLED.value
    assert by_id["req-2"].scheduler_state == ServingRequestState.TIMED_OUT.value
    assert by_id["req-3"].scheduler_state == ServingRequestState.REJECTED.value
    assert by_id["req-3"].scheduler_state_reason == "backpressure_rejected"
