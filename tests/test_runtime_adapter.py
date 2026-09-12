from __future__ import annotations

import io
import json
from urllib.error import HTTPError

import pytest

import routeinfra.adapters.runtime as runtime_module
from routeinfra.adapters import ManagedRuntimeAdapter, SGLangRuntimeAdapter, VLLMRuntimeAdapter
from routeinfra.contracts import ExecutionProfile, ModelVariant


class _Response:
    def __init__(self, payload: dict):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


class _Opener:
    def __init__(self, error_body: str):
        self.error_body = error_body
        self.urls = []

    def open(self, url, **kwargs):
        resolved_url = url if isinstance(url, str) else url.full_url
        self.urls.append(resolved_url)
        if resolved_url.endswith("/v1/chat/completions"):
            raise HTTPError(
                resolved_url,
                400,
                "bad request",
                hdrs=None,
                fp=io.BytesIO(self.error_body.encode("utf-8")),
            )
        return _Response({"choices": [{"text": "OK"}]})


def _adapter() -> ManagedRuntimeAdapter:
    return ManagedRuntimeAdapter(
        name="test-runtime",
        probe_command=["python", "--version"],
        command_factory=lambda model, profile, host, port: (),
    )


def _model() -> ModelVariant:
    return ModelVariant(
        variant_id="tiny",
        model_id="tiny",
        revision="rev",
        tokenizer_digest="tok",
        weight_digest="weights",
        architecture="gpt2",
        dtype="float32",
    )


def _profile(engine: str) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"{engine}-profile",
        engine=engine,
        backend="openai",
        device_kind="cuda",
        options={
            "model_path": ".ci_tiny_model",
            "gpu_memory_utilization": 0.2,
            "max_model_len": 64,
            "tensor_parallel_size": 1,
            "pipeline_parallel_size": 1,
            "enforce_eager": True,
        },
    )


def test_smoke_falls_back_to_completion_for_explicit_chat_template_error(monkeypatch) -> None:
    opener = _Opener("default chat template is no longer allowed")
    monkeypatch.setattr(runtime_module, "build_opener", lambda *args: opener)
    adapter = _adapter()
    adapter.endpoint = "http://127.0.0.1:8000"

    result = adapter.generate_smoke("tiny", prompt="Say OK")

    assert result["choices"]
    assert opener.urls == [
        "http://127.0.0.1:8000/v1/chat/completions",
        "http://127.0.0.1:8000/v1/completions",
    ]


def test_smoke_does_not_hide_unrelated_http_errors(monkeypatch) -> None:
    opener = _Opener("model is overloaded")
    monkeypatch.setattr(runtime_module, "build_opener", lambda *args: opener)
    adapter = _adapter()
    adapter.endpoint = "http://127.0.0.1:8000"

    with pytest.raises(HTTPError):
        adapter.generate_smoke("tiny")
    assert opener.urls == ["http://127.0.0.1:8000/v1/chat/completions"]


def test_external_server_commands_preserve_resource_profile() -> None:
    model = _model()
    vllm_command = VLLMRuntimeAdapter().build_command(
        model, _profile("vllm"), "127.0.0.1", 8000
    )
    sglang_command = SGLangRuntimeAdapter().build_command(
        model, _profile("sglang"), "127.0.0.1", 8001
    )

    assert "--gpu-memory-utilization" in vllm_command
    assert "0.2" in vllm_command
    assert "--max-model-len" in vllm_command
    assert "--enforce-eager" in vllm_command
    assert "--mem-fraction-static" in sglang_command
    assert "0.2" in sglang_command
    assert "--context-length" in sglang_command


def test_external_runtime_environment_preserves_operator_backend_choice(monkeypatch) -> None:
    monkeypatch.setenv("ROUTEINFRA_TEST_ENV", "inherited")
    profile = _profile("vllm")
    profile = ExecutionProfile(
        profile_id=profile.profile_id,
        engine=profile.engine,
        backend=profile.backend,
        device_kind=profile.device_kind,
        options={
            **profile.options,
            "attention_backend": "TORCH_SDPA",
            "environment": {"ROUTEINFRA_COMPONENT": "vllm"},
        },
    )

    environment = runtime_module._runtime_environment(profile)

    assert environment["ROUTEINFRA_TEST_ENV"] == "inherited"
    assert environment["ROUTEINFRA_COMPONENT"] == "vllm"
    assert environment["VLLM_ATTENTION_BACKEND"] == "TORCH_SDPA"


def test_managed_runtime_exposes_server_log_tail(tmp_path) -> None:
    adapter = _adapter()
    adapter.log_path = tmp_path / "runtime.log"
    adapter.log_path.write_text("startup\noperator failure: head size 8\n", encoding="utf-8")

    assert "operator failure: head size 8" in adapter.diagnostic_tail()
