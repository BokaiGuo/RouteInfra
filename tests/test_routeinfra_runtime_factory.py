# SPDX-License-Identifier: Apache-2.0
"""Tests for applying a RouteInfra decision to the existing engine factory."""

from __future__ import annotations

from routeinfra.core.data import InferenceRequest
from routeinfra.core.runtime_factory import (
    InferenceRuntimeConfig,
    route_inference_runtime_config,
)
from routeinfra.routing import (
    DeviceInfo,
    EnvironmentSnapshot,
    ModelInfo,
    RouteInfraRouter,
    RuntimeInfo,
)


def test_auto_runtime_config_applies_routeinfra_operator_decision():
    config = InferenceRuntimeConfig(
        framework="auto",
        preset="research",
        model_path="demo-model",
        batch_size=4,
        device="auto",
    )
    router = RouteInfraRouter(
        environment=EnvironmentSnapshot(
            device=DeviceInfo(
                kind="cuda",
                name="NVIDIA Test GPU",
                total_memory_bytes=16 * 1024**3,
                free_memory_bytes=12 * 1024**3,
                supports_bfloat16=True,
                supports_flash_attention=True,
            ),
            model=ModelInfo(
                model_ref="demo-model",
                source="huggingface",
                model_id="demo-model",
            ),
            runtimes={
                "fusion_infer": RuntimeInfo(
                    name="fusion_infer",
                    available=True,
                    verified=True,
                ),
            },
        )
    )

    routed, decision = route_inference_runtime_config(
        config,
        [
            InferenceRequest(
                prompt="alpha beta",
                input_len=2,
                output_len=8,
                request_id="r-0",
            ),
            InferenceRequest(
                prompt="alpha gamma",
                input_len=2,
                output_len=8,
                request_id="r-1",
            ),
        ],
        router=router,
    )

    assert decision.engine == "fusion_infer"
    assert routed.framework == "fusion_infer"
    assert routed.preset == "research"
    assert routed.extra["cache_policy"] == "local_paged"
    assert routed.extra["routeinfra"]["operator"] == "paged_kv+continuous_batching"
    assert routed.dtype == "bfloat16"
    assert routed.attn_implementation == "flash_attention_2"


def test_explicit_framework_is_not_rewritten_by_routeinfra():
    config = InferenceRuntimeConfig(
        framework="baseline",
        preset="research",
        model_path="demo-model",
    )

    routed, decision = route_inference_runtime_config(
        config,
        [InferenceRequest(prompt="alpha", input_len=1, output_len=2)],
    )

    assert routed is config
    assert decision is None
