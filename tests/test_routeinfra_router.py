# SPDX-License-Identifier: Apache-2.0
"""Tests for RouteInfra's device/model/runtime routing contract."""

from __future__ import annotations

import json

import pytest

from routeinfra.routing import (
    DeviceInfo,
    EnvironmentSnapshot,
    ModelInfo,
    RouteInfraRouter,
    RouteSelectionError,
    RuntimeInfo,
    WorkloadProfile,
)


def _environment(*, model_source: str = "huggingface", model_running: bool = False):
    model = ModelInfo(
        model_ref="demo-model",
        source=model_source,
        model_id="demo-model",
        parameter_count=7_000_000_000,
        context_length=131_072,
        running=model_running,
    )
    return EnvironmentSnapshot(
        device=DeviceInfo(
            kind="cuda",
            name="NVIDIA Test GPU",
            index=0,
            total_memory_bytes=16 * 1024**3,
            free_memory_bytes=12 * 1024**3,
            compute_capability="12.0",
            supports_bfloat16=True,
            supports_flash_attention=True,
        ),
        model=model,
        runtimes={
            "ollama": RuntimeInfo(
                name="ollama",
                available=True,
                version="0.20.6",
                endpoint="http://127.0.0.1:11434",
                healthy=model_source == "ollama",
                running_models=("demo-model",) if model_running else (),
            ),
            "fusion_infer": RuntimeInfo(
                name="fusion_infer",
                available=True,
                verified=True,
            ),
        },
    )


def test_routeinfra_prefers_a_currently_running_model():
    router = RouteInfraRouter(environment=_environment(model_source="ollama", model_running=True))

    decision = router.route(
        "demo-model",
        WorkloadProfile(input_tokens=64, output_tokens=32, batch_size=1),
    )

    assert decision.engine == "ollama"
    assert decision.inference_backend == "llama.cpp"
    assert decision.operator == "ollama.generate"
    assert any("currently running" in reason for reason in decision.reasons)
    assert decision.receipt["selected"]["engine"] == "ollama"
    json.dumps(decision.receipt)


def test_routeinfra_selects_execution_operator_from_workload_shape():
    router = RouteInfraRouter(environment=_environment())

    short = router.route(
        "demo-model",
        WorkloadProfile(input_tokens=128, output_tokens=32, batch_size=4),
    )
    long_prefix = router.route(
        "demo-model",
        WorkloadProfile(
            input_tokens=16_384,
            output_tokens=128,
            batch_size=1,
            prefix_reuse_ratio=0.9,
        ),
    )

    assert short.engine == "fusion_infer"
    assert short.operator == "paged_kv+continuous_batching"
    assert short.inference_backend == "torch.cuda"
    assert long_prefix.engine == "fusion_infer"
    assert long_prefix.operator == "radix_kv+prefix_chain"
    assert long_prefix.receipt["workload"]["prefix_reuse_ratio"] == 0.9


def test_routeinfra_does_not_select_an_unloaded_ollama_model_by_default():
    environment = _environment(model_source="ollama", model_running=False)
    router = RouteInfraRouter(environment=environment)

    with pytest.raises(RouteSelectionError, match="currently running"):
        router.route(
            "demo-model",
            WorkloadProfile(input_tokens=32, output_tokens=16),
        )


def test_routeinfra_exposes_rejection_reasons():
    environment = _environment()
    environment.device = DeviceInfo(kind="cpu", name="CPU", total_memory_bytes=1, free_memory_bytes=1)
    environment.runtimes["fusion_infer"] = RuntimeInfo(
        name="fusion_infer", available=False, reason="disabled for test"
    )
    router = RouteInfraRouter(environment=environment)

    with pytest.raises(RouteSelectionError) as error:
        router.route("demo-model", WorkloadProfile(input_tokens=32, output_tokens=16))

    assert "disabled for test" in str(error.value)
    assert error.value.receipt["candidates"]
