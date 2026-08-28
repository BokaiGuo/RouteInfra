# SPDX-License-Identifier: Apache-2.0
"""Tests for the local Ollama execution adapter."""

from __future__ import annotations

from routeinfra.core.data import InferenceRequest
from routeinfra.core.engines.base import EngineRunConfig
from routeinfra.core.engines.ollama import OllamaEngine


def test_ollama_engine_normalizes_generate_response(monkeypatch):
    calls = []

    def fake_post(endpoint, payload, timeout_s):
        calls.append((endpoint, payload, timeout_s))
        return {
            "response": "generated",
            "prompt_eval_count": 4,
            "eval_count": 2,
        }

    monkeypatch.setattr("routeinfra.core.engines.ollama._post_json", fake_post)
    engine = OllamaEngine(
        EngineRunConfig(
            engine="ollama",
            model_path="ollama://qwen2.5-coder:7b",
            max_new_tokens=16,
            temperature=0.2,
            top_p=0.8,
            extra={"ollama_endpoint": "http://127.0.0.1:11434"},
        )
    )

    result = engine.generate(
        [InferenceRequest(prompt="write code", input_len=3, output_len=5, request_id="req-1")]
    )

    assert result.outputs == ["generated"]
    assert result.input_tokens == [4]
    assert result.output_tokens == [2]
    assert result.request_metrics[0].scheduler_state == "finished"
    assert result.metadata["inference_backend"] == "llama.cpp"
    assert calls[0][0].endswith("/api/generate")
    assert calls[0][1]["model"] == "qwen2.5-coder:7b"
