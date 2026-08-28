"""Tests for Engine dummy generate."""

from routeinfra import Engine, EngineConfig, GenerateResult


def test_engine_dummy_generate():
    config = EngineConfig(model_id="qwen")
    engine = Engine(config, tokenizer=None, model=None)
    result = engine.generate("Hello world", {"max_tokens": 32, "temperature": 0.7}, scope="scope::qwen")
    assert isinstance(result, GenerateResult)
    assert result.text == "OK"
    assert result.prompt_tokens >= 0
    assert result.completion_tokens >= 0
    assert result.finish_reason == "stop"
    assert result.metadata["dummy_result"] is True
    assert result.metadata["dummy_reason"] == "generate_baseline_missing_runtime"
