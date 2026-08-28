# SPDX-License-Identifier: Apache-2.0
"""Tests for the stable config contract."""

from __future__ import annotations

from pathlib import Path

import pytest

from routeinfra.core.config import (
    ConfigValidationError,
    load_config_document,
    resolve_benchmark_config,
    resolve_inference_config,
)


def _write_config(path: Path, text: str) -> Path:
    path.write_text(text.strip() + "\n", encoding="utf-8")
    return path


def _base_config_text() -> str:
    return """
schema_version: "1.0"
defaults:
  inference:
    framework: fusion_infer
    preset: research
    model_path: /models/default
    tokenizer_path: null
    trust_remote_code: false
    dtype: float16
    device: auto
    batch_size: 1
    max_new_tokens: 64
    temperature: 0.0
    top_p: 1.0
  request:
    dataset_path: null
    input_len: 8
    output_len: 4
    num_samples: 2
  benchmark:
    batch_sizes: [1, 2]
    cache_policies: [local_paged]
    schedule_policies: [length_asc]
  parallel:
    parallel_strategy: none
    tensor_parallel_size: 1
    pipeline_parallel_size: 1
    gpu_memory_utilization: 0.8
    max_model_len: 4096
    swap_space: 2
    cpu_offload_gb: 0
    enforce_eager: false
  optimization:
    use_compile: false
    use_amp: true
    compile_backend: inductor
    compile_mode: default
    attn_implementation: sdpa
  runtime:
    remote_kv_endpoint: null
    remote_kv_model_config: null
    max_queue_size: null
    request_timeout_s: 1.0
  output:
    output_dir: null
    output_metrics: null
    observability_jsonl: null
    observability_append: false
  extra:
    schedule_policy: length_asc
profiles:
  research:
    description: Mainline profile
    inference:
      batch_size: 2
    request:
      num_samples: 4
    extra:
      cache_policy: local_inmemory
"""


def test_resolve_inference_config_applies_override_precedence(tmp_path):
    config_path = _write_config(tmp_path / "config.yaml", _base_config_text())
    env = {
        "ROUTEINFRA_BATCH_SIZE": "3",
        "ROUTEINFRA_TOP_P": "0.95",
    }
    resolved = resolve_inference_config(
        config_path=str(config_path),
        profile_name="research",
        env=env,
        cli_overrides={
            "inference": {"batch_size": 4, "temperature": 0.2},
            "request": {"num_samples": 6},
            "extra": {"cache_policy": "local_paged"},
        },
    )

    assert resolved.inference["batch_size"] == 4
    assert resolved.inference["top_p"] == 0.95
    assert resolved.inference["temperature"] == 0.2
    assert resolved.request["num_samples"] == 6
    assert resolved.extra["cache_policy"] == "local_paged"
    assert resolved.sources["inference.batch_size"] == "cli"
    assert resolved.sources["inference.top_p"] == "env"
    assert resolved.sources["request.num_samples"] == "cli"


def test_resolve_inference_config_normalizes_legacy_framework_alias(tmp_path):
    config_path = _write_config(tmp_path / "config.yaml", _base_config_text())
    resolved = resolve_inference_config(
        config_path=str(config_path),
        profile_name="research",
        cli_overrides={"inference": {"framework": "mooncake"}},
    )

    assert resolved.inference["framework"] == "fusion_infer"
    assert resolved.inference["preset"] == "mooncake"


def test_resolve_inference_config_accepts_routeinfra_auto_framework(tmp_path):
    config_path = _write_config(tmp_path / "config.yaml", _base_config_text())
    resolved = resolve_inference_config(
        config_path=str(config_path),
        profile_name="research",
        cli_overrides={"inference": {"framework": "auto"}},
    )

    assert resolved.inference["framework"] == "auto"
    assert resolved.inference["preset"] == "research"


def test_resolve_inference_config_supports_observability_output_settings(tmp_path):
    config_path = _write_config(tmp_path / "config.yaml", _base_config_text())
    resolved = resolve_inference_config(
        config_path=str(config_path),
        profile_name="research",
        env={"ROUTEINFRA_OBSERVABILITY_JSONL": "artifacts/obs.jsonl"},
        cli_overrides={"output": {"observability_append": True}},
    )

    assert resolved.output["observability_jsonl"] == "artifacts/obs.jsonl"
    assert resolved.output["observability_append"] is True
    assert resolved.sources["output.observability_jsonl"] == "env"
    assert resolved.sources["output.observability_append"] == "cli"


def test_resolve_inference_config_supports_remote_kv_model_config_json_env(tmp_path):
    config_path = _write_config(tmp_path / "config.yaml", _base_config_text())
    resolved = resolve_inference_config(
        config_path=str(config_path),
        profile_name="research",
        env={
            "ROUTEINFRA_REMOTE_KV_ENDPOINT": "http://127.0.0.1:8080",
            "ROUTEINFRA_REMOTE_KV_MODEL_CONFIG_JSON": '{"num_layers": 32, "num_kv_heads": 8, "head_size": 128}',
        },
    )

    assert resolved.runtime["remote_kv_endpoint"] == "http://127.0.0.1:8080"
    assert resolved.runtime["remote_kv_model_config"] == {
        "num_layers": 32,
        "num_kv_heads": 8,
        "head_size": 128,
    }
    assert resolved.sources["runtime.remote_kv_model_config"] == "env"


def test_resolve_inference_config_requires_model_config_for_real_remote_kv(tmp_path):
    config_path = _write_config(tmp_path / "config.yaml", _base_config_text())

    with pytest.raises(ConfigValidationError, match="runtime.remote_kv_model_config"):
        resolve_inference_config(
            config_path=str(config_path),
            profile_name="research",
            cli_overrides={
                "runtime": {
                    "remote_kv_endpoint": "http://127.0.0.1:8080",
                }
            },
        )


def test_resolve_benchmark_config_requires_model_path(tmp_path):
    config_path = _write_config(
        tmp_path / "config.yaml",
        _base_config_text().replace("/models/default", "null"),
    )

    with pytest.raises(ConfigValidationError, match="inference.model_path"):
        resolve_benchmark_config(
            config_path=str(config_path),
            profile_name="research",
        )


def test_load_config_document_supports_legacy_shape(tmp_path):
    config_path = _write_config(
        tmp_path / "legacy.yaml",
        """
inference:
  dataset: data/test.json
  model: /models/legacy
  tokenizer: /models/tokenizer
  batch_size: 2
  max_new_tokens: 32
  temperature: 0.0
  top_p: 1.0
  dtype: float16
  device: auto
  trust_remote_code: false
parallel:
  tensor_parallel_size: 1
  pipeline_parallel_size: 1
  data_parallel_size: 1
  strategy: none
optimization:
  use_compile: false
  use_amp: true
  enable_graph_optimization: false
""",
    )

    _, document = load_config_document(str(config_path))
    assert document["defaults"]["inference"]["model_path"] == "/models/legacy"
    assert document["defaults"]["inference"]["tokenizer_path"] == "/models/tokenizer"
    assert document["defaults"]["request"]["dataset_path"] == "data/test.json"
    assert document["defaults"]["parallel"]["parallel_strategy"] == "none"


def test_resolve_inference_config_uses_empty_research_profile_for_legacy_config(tmp_path):
    config_path = _write_config(
        tmp_path / "legacy.yaml",
        """
inference:
  model: /models/legacy
  tokenizer: null
  batch_size: 1
  max_new_tokens: 32
  temperature: 0.0
  top_p: 1.0
  dtype: float16
  device: auto
  trust_remote_code: false
parallel:
  tensor_parallel_size: 1
  pipeline_parallel_size: 1
  strategy: none
optimization:
  use_compile: false
  use_amp: true
request:
  input_len: 6
  output_len: 2
  num_samples: 3
""",
    )

    resolved = resolve_inference_config(config_path=str(config_path))
    assert resolved.profile_name == "research"
    assert resolved.inference["model_path"] == "/models/legacy"
    assert resolved.request["input_len"] == 6
