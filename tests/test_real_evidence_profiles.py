# SPDX-License-Identifier: Apache-2.0
"""Tests for standardized real-evidence benchmark profiles."""

from __future__ import annotations

from pathlib import Path

from routeinfra.core.config import resolve_benchmark_config


def test_real_remote_hybrid_profile_loads_with_required_overrides():
    config_path = Path("configs/benchmark_real_evidence.yaml")
    resolved = resolve_benchmark_config(
        config_path=str(config_path),
        profile_name="real_remote_hybrid",
        cli_overrides={
            "inference": {"model_path": "/models/real"},
            "request": {"dataset_path": "/data/real.json"},
            "runtime": {
                "remote_kv_endpoint": "http://127.0.0.1:18080",
                "remote_kv_model_config": {
                    "num_layers": 32,
                    "num_kv_heads": 8,
                    "head_size": 128,
                },
            },
        },
    )

    assert resolved.inference["preset"] == "remote_hybrid"
    assert resolved.benchmark["cache_policies"] == ["remote_hybrid"]
    assert resolved.runtime["request_timeout_s"] == 5.0


def test_real_long_context_profile_sets_long_context_defaults():
    config_path = Path("configs/benchmark_real_evidence.yaml")
    resolved = resolve_benchmark_config(
        config_path=str(config_path),
        profile_name="real_long_context",
        cli_overrides={
            "inference": {"model_path": "/models/real"},
        },
    )

    assert resolved.request["input_len"] == 4096
    assert resolved.request["output_len"] == 512
    assert resolved.parallel["max_model_len"] == 8192
