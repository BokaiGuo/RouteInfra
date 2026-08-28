# SPDX-License-Identifier: Apache-2.0
"""Tests for async request handles and live cancel API."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import torch

from routeinfra.core.data import InferenceRequest
from routeinfra.core.engines.base import EngineRunConfig
from routeinfra.core.engines.fusion_infer import FusionInferEngine
from routeinfra.core.presets import merge_preset_extra
from routeinfra.fusion_infer.engine import FusionEngine, FusionEngineConfig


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


class SlowDummyModel:
    def __init__(self, step_sleep_s: float = 0.02) -> None:
        self.config = SimpleNamespace(
            num_hidden_layers=2,
            num_attention_heads=2,
            hidden_size=8,
        )
        self.step_sleep_s = step_sleep_s

    def __call__(self, input_ids, use_cache=True, past_key_values=None, attention_mask=None):
        del use_cache, attention_mask
        time.sleep(self.step_sleep_s)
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


def _build_engine() -> FusionInferEngine:
    config = EngineRunConfig(
        engine="fusion_infer",
        model_path="dummy",
        batch_size=1,
        max_new_tokens=6,
        device="cpu",
        extra=merge_preset_extra(
            "remote_hybrid",
            {
                "remote_kv_endpoint": "mock://kv",
                "hybrid_max_queue_size": 8,
                "schedule_policy": "fifo",
            },
        ),
    )
    engine = FusionInferEngine(config)
    engine._engine = FusionEngine(
        config=FusionEngineConfig(device="cpu", use_amp=False),
        tokenizer=DummyTokenizer(),
        model=SlowDummyModel(),
        kvstore=None,
    )
    return engine


def test_async_server_submit_and_result_roundtrip():
    engine = _build_engine()
    server = engine.create_async_server(manage_engine_lifecycle=False)
    try:
        server.start()
        handle = server.submit(
            InferenceRequest(
                prompt="alpha beta gamma",
                input_len=3,
                output_len=3,
                request_id="req-async-0",
            )
        )
        result = handle.result(timeout=5.0)
        assert result.request_id == "req-async-0"
        assert result.state == "finished"
        assert result.finish_reason in {"stop", "length"}
        assert result.metrics is not None
        assert result.metrics.completion_tokens >= 1
        assert handle.done()
    finally:
        server.close()


def test_async_server_stream_events_roundtrip():
    engine = _build_engine()
    server = engine.create_async_server(manage_engine_lifecycle=False)
    try:
        server.start()
        handle = server.submit(
            InferenceRequest(
                prompt="alpha beta gamma",
                input_len=3,
                output_len=4,
                request_id="req-async-stream",
            )
        )
        events = list(handle.events(timeout=5.0))
        result = handle.result(timeout=5.0)
        token_events = [event for event in events if event.event_type == "token"]
        assert token_events
        assert events[-1].is_terminal
        assert events[-1].event_type == "finished"
        assert events[-1].output_text == result.output_text
        assert handle.output_text() == result.output_text
    finally:
        server.close()


def test_async_server_live_cancel_running_request():
    engine = _build_engine()
    server = engine.create_async_server(manage_engine_lifecycle=False)
    try:
        server.start()
        handle = server.submit(
            InferenceRequest(
                prompt="alpha beta gamma delta epsilon",
                input_len=5,
                output_len=8,
                request_id="req-async-cancel",
            )
        )
        deadline = time.time() + 5.0
        while time.time() < deadline and handle.state() not in {"running", "finished", "cancelled"}:
            time.sleep(0.01)
        assert handle.state() in {"running", "finished", "cancelled"}
        if handle.state() == "running":
            assert handle.cancel()
        result = handle.result(timeout=5.0)
        assert result.state in {"cancelled", "finished"}
        if result.state == "cancelled":
            assert result.finish_reason == "cancelled_live"
    finally:
        server.close()


def test_async_server_close_cancels_queued_request_handles():
    engine = _build_engine()
    server = engine.create_async_server(manage_engine_lifecycle=False)
    try:
        server.start()
        first = server.submit(
            InferenceRequest(
                prompt="alpha beta gamma delta epsilon",
                input_len=5,
                output_len=8,
                request_id="req-async-close-0",
            )
        )
        second = server.submit(
            InferenceRequest(
                prompt="theta iota kappa lambda mu",
                input_len=5,
                output_len=8,
                request_id="req-async-close-1",
            )
        )
        deadline = time.time() + 5.0
        while time.time() < deadline and first.state() not in {"running", "finished", "cancelled"}:
            time.sleep(0.01)
        server.close()
        result = second.result(timeout=1.0)
        assert result.state == "cancelled"
        assert result.finish_reason == "server_stopped"
    finally:
        server.close()


def test_async_server_asyncio_handle_api():
    async def _run() -> None:
        engine = _build_engine()
        server = engine.create_async_server(manage_engine_lifecycle=False)
        try:
            server.start()
            handle = server.submit(
                InferenceRequest(
                    prompt="alpha beta gamma delta",
                    input_len=4,
                    output_len=4,
                    request_id="req-async-await",
                )
            )
            events = []
            async for event in handle.aevents(timeout=5.0):
                events.append(event)
            result = await handle.aresult(timeout=5.0)
            assert any(event.event_type == "token" for event in events)
            assert events[-1].is_terminal
            assert result.state == "finished"
            assert result.output_text == events[-1].output_text
        finally:
            server.close()

    asyncio.run(_run())
