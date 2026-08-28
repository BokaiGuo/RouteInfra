# SPDX-License-Identifier: Apache-2.0
"""Tests for benchmark harness provenance and schema output."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from routeinfra.benchmark.harness import (
    BENCHMARK_SCHEMA_VERSION,
    BenchmarkCase,
    run_benchmark_case,
    run_benchmark_suite,
)
from routeinfra.core.engines.base import EngineRunResult
from routeinfra.core.engines.fusion_infer import FusionInferEngine
from routeinfra.fusion_infer.engine import FusionEngine, FusionEngineConfig
from routeinfra.fusion_infer.kv_controller import (
    HybridKVStoreAdapter,
    InMemoryKVCacheAdapter,
    RemoteKVAdapter,
    clear_mock_remote_kv_services,
)
from routeinfra.core.runtime_metrics import RequestRunMetrics


class DummyBenchmarkEngine:
    """Minimal engine stub for benchmark harness tests."""

    def __init__(self, config) -> None:
        self.config = config
        self.warmup_calls: list[list[str]] = []

    def setup(self) -> None:
        return None

    def teardown(self) -> None:
        return None

    def warmup_kv_cache(self, prefix_texts):
        self.warmup_calls.append(list(prefix_texts))
        return len(prefix_texts)

    def generate(self, requests):
        outputs = [f"ok-{idx}" for idx, _ in enumerate(requests)]
        input_tokens = [req.input_len for req in requests]
        output_tokens = [max(1, req.output_len) for req in requests]
        metrics = [
            RequestRunMetrics(
                request_id=req.request_id or f"req-{idx}",
                admission_delay_ms=0.5,
                queue_latency_ms=1.0,
                ttft_ms=2.0,
                tpot_ms=3.0,
                run_latency_ms=3.5,
                latency_ms=4.0,
                prompt_tokens=req.input_len,
                completion_tokens=max(1, req.output_len),
                finish_reason="stop",
                cache_hit_tokens=1 if idx == 0 else 0,
                matched_tokens=2 if idx == 0 else 0,
                effective_cache_hit_tokens=1 if idx == 0 else 0,
                prefetch_attempted=idx == 0,
                prefetch_timeout=idx == 0,
                scheduler_state="finished",
                scheduler_state_reason="stop",
            )
            for idx, req in enumerate(requests)
        ]
        return EngineRunResult(
            elapsed_time=2.0,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            outputs=outputs,
            metadata={
                "cache_policy": self.config.extra.get("cache_policy"),
                "schedule_policy": self.config.extra.get("schedule_policy"),
            },
            request_metrics=metrics,
        )


class DummyRejectedBenchmarkEngine(DummyBenchmarkEngine):
    def generate(self, requests):
        result = super().generate(requests)
        result.metadata = {
            **dict(result.metadata),
            "dummy_result": True,
            "dummy_result_reasons": ["smoke_dummy_guard"],
        }
        return result


class ConfigCapturingBenchmarkEngine(DummyBenchmarkEngine):
    last_config = None

    def __init__(self, config) -> None:
        type(self).last_config = config
        super().__init__(config)


class DummyTokenizer:
    eos_token_id = 0
    pad_token_id = 0

    def __call__(self, text, return_tensors="pt", padding=False, truncation=False, add_special_tokens=False):
        import torch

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
        import torch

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


class DummyHybridBenchmarkEngine:
    """Benchmark engine using the real hybrid runtime with mock remote KV."""

    def __init__(self, config) -> None:
        self.config = config
        self.delegate: FusionInferEngine | None = None

    def setup(self) -> None:
        clear_mock_remote_kv_services()
        remote_endpoint = self.config.extra.get(
            "remote_kv_endpoint",
            "mock://benchmark-hybrid?mode=hit&matched_len=4&effective_len=4&num_layers=2&num_kv_heads=2&head_size=4&device=cpu",
        )

        remote = RemoteKVAdapter(
            endpoint=remote_endpoint,
            stub_mode=False,
            model_config={
                "num_layers": 2,
                "num_kv_heads": 2,
                "head_size": 4,
                "device": "cpu",
            },
        )
        hybrid = HybridKVStoreAdapter(
            remote,
            InMemoryKVCacheAdapter(),
            use_put_back=True,
        )

        self.delegate = FusionInferEngine(self.config)
        self.delegate._engine = FusionEngine(
            config=FusionEngineConfig(device="cpu", use_amp=False, prefetch_min_tokens=2),
            tokenizer=DummyTokenizer(),
            model=DummyModel(),
            kvstore=hybrid,
        )

    def teardown(self) -> None:
        clear_mock_remote_kv_services()

    def warmup_kv_cache(self, prefix_texts):
        if self.delegate is None:
            return 0
        return self.delegate.warmup_kv_cache(prefix_texts)

    def generate(self, requests):
        if self.delegate is None:
            raise RuntimeError("delegate 未初始化")
        return self.delegate.generate(requests)


def _write_shared_prefix_dataset(path):
    path.write_text(
        json.dumps(
            [
                {
                    "request_id": "req-0",
                    "prompt": "shared prefix for benchmark harness alpha",
                    "input_len": 6,
                    "output_len": 2,
                },
                {
                    "request_id": "req-1",
                    "prompt": "shared prefix for benchmark harness beta",
                    "input_len": 6,
                    "output_len": 2,
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def test_run_benchmark_case_emits_schema_and_provenance(tmp_path, monkeypatch):
    dataset_path = tmp_path / "shared.json"
    _write_shared_prefix_dataset(dataset_path)
    monkeypatch.setattr(
        "routeinfra.benchmark.harness.get_engine_class",
        lambda _framework: DummyBenchmarkEngine,
    )
    monkeypatch.setattr(
        "routeinfra.benchmark.harness.git_metadata",
        lambda: {
            "git_commit": "deadbeef",
            "git_branch": "main",
            "git_dirty": False,
        },
    )

    case = BenchmarkCase(
        name="schema_case",
        model_path="dummy-model",
        dataset_path=str(dataset_path),
        batch_size=2,
        cache_policy="local_paged",
        schedule_policy="length_asc",
    )
    record = run_benchmark_case(case, run_id="run-123", generated_at="2026-04-17T00:00:00Z")

    assert record["schema_version"] == BENCHMARK_SCHEMA_VERSION
    assert record["provenance"]["run_id"] == "run-123"
    assert record["provenance"]["generated_at"] == "2026-04-17T00:00:00Z"
    assert record["provenance"]["git_commit"] == "deadbeef"
    assert record["provenance"]["warmup_applied"] is True
    assert record["provenance"]["shared_prefix_chars"] >= 20
    assert record["provenance"]["request_source"]["request_count"] == 2
    assert record["provenance"]["model_identity"]["path_digest"]
    assert record["provenance"]["remote_backend_mode"] == "local_only"
    assert record["hardware"]["gpu_topology"]["gpu_count"] == record["hardware"]["gpu_count"]
    assert record["metrics"]["actual_prompt_token_stats"]["max"] == 6
    assert record["metrics"]["avg_matched_tokens"] == 1.0
    assert record["metrics"]["prefetch_timeout_count"] == 1


def test_run_benchmark_case_can_disable_benchmark_warmup(tmp_path, monkeypatch):
    dataset_path = tmp_path / "shared.json"
    _write_shared_prefix_dataset(dataset_path)
    monkeypatch.setattr(
        "routeinfra.benchmark.harness.get_engine_class",
        lambda _framework: DummyBenchmarkEngine,
    )

    case = BenchmarkCase(
        name="no_warmup_case",
        model_path="dummy-model",
        dataset_path=str(dataset_path),
        batch_size=2,
        cache_policy="local_paged",
        schedule_policy="length_asc",
        enable_benchmark_warmup=False,
    )
    record = run_benchmark_case(case)

    assert record["provenance"]["warmup_applied"] is False
    assert record["provenance"]["warmup_prefix_count"] == 0


def test_run_benchmark_suite_persists_manifest_and_summary(tmp_path, monkeypatch):
    dataset_path = tmp_path / "shared.json"
    output_dir = tmp_path / "results"
    _write_shared_prefix_dataset(dataset_path)
    monkeypatch.setattr(
        "routeinfra.benchmark.harness.get_engine_class",
        lambda _framework: DummyBenchmarkEngine,
    )
    monkeypatch.setattr(
        "routeinfra.benchmark.harness.git_metadata",
        lambda: {
            "git_commit": "deadbeef",
            "git_branch": "main",
            "git_dirty": True,
        },
    )

    cases = [
        BenchmarkCase(
            name="suite_case_a",
            model_path="dummy-model",
            dataset_path=str(dataset_path),
            batch_size=1,
            cache_policy="local_paged",
            schedule_policy="length_asc",
        ),
        BenchmarkCase(
            name="suite_case_b",
            model_path="dummy-model",
            dataset_path=str(dataset_path),
            batch_size=2,
            cache_policy="local_inmemory",
            schedule_policy="prefix_chain",
        ),
    ]

    records = run_benchmark_suite(cases, output_dir=output_dir)
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    summary = (output_dir / "summary.csv").read_text(encoding="utf-8")

    assert len(records) == 2
    assert manifest["schema_version"] == BENCHMARK_SCHEMA_VERSION
    assert manifest["git_commit"] == "deadbeef"
    assert "schema_version,run_id,git_commit,warmup_applied" in summary
    assert "model_path_digest" in summary
    assert "remote_backend_mode" in summary
    assert "actual_prompt_tokens_max" in summary
    assert "config_profile" in summary
    assert "avg_matched_tokens" in summary
    assert records[0]["provenance"]["run_id"] == records[1]["provenance"]["run_id"]


def test_run_benchmark_case_supports_mock_remote_hybrid_metrics(tmp_path, monkeypatch):
    dataset_path = tmp_path / "shared_hybrid.json"
    dataset_path.write_text(
        json.dumps(
                [
                    {
                        "request_id": "req-0",
                        "prompt": "a b c d u v",
                        "input_len": 6,
                        "output_len": 2,
                    },
                    {
                        "request_id": "req-1",
                        "prompt": "a b c d x y",
                        "input_len": 6,
                        "output_len": 2,
                    },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "routeinfra.benchmark.harness.get_engine_class",
        lambda _framework: DummyHybridBenchmarkEngine,
    )
    monkeypatch.setattr(
        "routeinfra.benchmark.harness.git_metadata",
        lambda: {
            "git_commit": "deadbeef",
            "git_branch": "main",
            "git_dirty": False,
        },
    )

    case = BenchmarkCase(
        name="mock_remote_hybrid_case",
        model_path="dummy-model",
        dataset_path=str(dataset_path),
        framework="fusion_infer",
        preset="remote_hybrid",
        batch_size=1,
        cache_policy="remote_hybrid",
        schedule_policy="fifo",
        remote_kv_endpoint="mock://benchmark-hybrid?mode=hit&matched_len=4&effective_len=4&num_layers=2&num_kv_heads=2&head_size=4&device=cpu",
    )
    record = run_benchmark_case(case)

    assert record["result_metadata"]["execution_mode"] == "hybrid_serving_runtime"
    assert record["provenance"]["remote_backend_mode"] == "mock"
    assert record["provenance"]["remote_backend_identity"]["backend_type"] == "mock_remote_kv"
    assert record["metrics"]["request_count"] == 2
    assert record["metrics"]["prefetch_attempt_count"] == 2
    assert record["metrics"]["prefetch_timeout_count"] == 0
    assert record["metrics"]["avg_matched_tokens"] == 4.0
    assert record["metrics"]["avg_effective_cache_hit_tokens"] == 4.0


def test_run_benchmark_case_requires_model_config_for_real_remote_kv(tmp_path):
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(
        json.dumps(
            [
                {
                    "request_id": "req-0",
                    "prompt": "alpha beta gamma",
                    "input_len": 3,
                    "output_len": 2,
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    case = BenchmarkCase(
        name="real_remote_missing_model_config",
        model_path="dummy-model",
        dataset_path=str(dataset_path),
        preset="remote_hybrid",
        remote_kv_endpoint="http://127.0.0.1:8080",
        cache_policy="remote_hybrid",
    )

    with pytest.raises(ValueError, match="remote_kv_model_config"):
        run_benchmark_case(case)


def test_run_benchmark_case_includes_remote_model_layout_metadata(tmp_path, monkeypatch):
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(
        json.dumps(
            [
                {
                    "request_id": "req-0",
                    "prompt": "alpha beta gamma",
                    "input_len": 3,
                    "output_len": 2,
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "routeinfra.benchmark.harness.get_engine_class",
        lambda _framework: ConfigCapturingBenchmarkEngine,
    )

    case = BenchmarkCase(
        name="real_remote_layout_case",
        model_path="dummy-model",
        dataset_path=str(dataset_path),
        preset="remote_hybrid",
        dtype="float16",
        tensor_parallel_size=2,
        remote_kv_endpoint="http://127.0.0.1:8080",
        remote_kv_model_config={
            "num_layers": 22,
            "num_kv_heads": 4,
            "head_size": 64,
        },
        cache_policy="remote_hybrid",
    )

    run_benchmark_case(case)
    extra = ConfigCapturingBenchmarkEngine.last_config.extra

    assert extra["remote_kv_model_config"]["dtype"] == "float16"
    assert extra["remote_kv_model_config"]["tp_size"] == 2
    assert extra["remote_kv_model_config"]["dp_size"] == 1
    assert extra["dp_client_id"] == 0


def test_run_benchmark_case_supports_explicit_remote_dp_client_id(tmp_path, monkeypatch):
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(
        json.dumps(
            [
                {
                    "request_id": "req-0",
                    "prompt": "alpha beta gamma",
                    "input_len": 3,
                    "output_len": 2,
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "routeinfra.benchmark.harness.get_engine_class",
        lambda _framework: ConfigCapturingBenchmarkEngine,
    )

    case = BenchmarkCase(
        name="remote_dp_client_id_case",
        model_path="dummy-model",
        dataset_path=str(dataset_path),
        preset="remote_hybrid",
        dtype="float16",
        remote_kv_endpoint="http://127.0.0.1:8080",
        remote_kv_dp_client_id=7,
        remote_kv_model_config={
            "num_layers": 22,
            "num_kv_heads": 4,
            "head_size": 64,
        },
        cache_policy="remote_hybrid",
    )

    run_benchmark_case(case)

    assert ConfigCapturingBenchmarkEngine.last_config.extra["dp_client_id"] == 7


def test_run_benchmark_case_rejects_dummy_result_metadata(tmp_path, monkeypatch):
    dataset_path = tmp_path / "shared_dummy.json"
    _write_shared_prefix_dataset(dataset_path)
    monkeypatch.setattr(
        "routeinfra.benchmark.harness.get_engine_class",
        lambda _framework: DummyRejectedBenchmarkEngine,
    )

    case = BenchmarkCase(
        name="dummy_guard_case",
        model_path="dummy-model",
        dataset_path=str(dataset_path),
        batch_size=1,
        cache_policy="local_inmemory",
        schedule_policy="fifo",
    )

    with pytest.raises(ValueError, match="produced dummy result"):
        run_benchmark_case(case)


def test_run_benchmark_case_supports_mock_remote_partial_hit_metrics(tmp_path, monkeypatch):
    dataset_path = tmp_path / "shared_partial.json"
    dataset_path.write_text(
        json.dumps(
                [
                    {
                        "request_id": "req-0",
                        "prompt": "a b c d u v",
                        "input_len": 6,
                        "output_len": 2,
                    },
                    {
                        "request_id": "req-1",
                        "prompt": "a b c d x y",
                        "input_len": 6,
                        "output_len": 2,
                    },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "routeinfra.benchmark.harness.get_engine_class",
        lambda _framework: DummyHybridBenchmarkEngine,
    )
    monkeypatch.setattr(
        "routeinfra.benchmark.harness.git_metadata",
        lambda: {
            "git_commit": "deadbeef",
            "git_branch": "main",
            "git_dirty": False,
        },
    )

    case = BenchmarkCase(
        name="mock_remote_hybrid_partial_case",
        model_path="dummy-model",
        dataset_path=str(dataset_path),
        framework="fusion_infer",
        preset="remote_hybrid",
        batch_size=1,
        cache_policy="remote_hybrid",
        schedule_policy="fifo",
        remote_kv_endpoint="mock://benchmark-hybrid-partial?mode=partial&matched_len=4&effective_len=2&num_layers=2&num_kv_heads=2&head_size=4&device=cpu",
    )
    record = run_benchmark_case(case)

    assert record["metrics"]["request_count"] == 2
    assert record["metrics"]["prefetch_attempt_count"] == 2
    assert record["metrics"]["prefetch_timeout_count"] == 0
    assert record["metrics"]["avg_matched_tokens"] == 4.0
    assert record["metrics"]["avg_effective_cache_hit_tokens"] == 2.0


def test_run_benchmark_case_supports_mock_remote_timeout_fallback_metrics(tmp_path, monkeypatch):
    dataset_path = tmp_path / "shared_timeout.json"
    dataset_path.write_text(
        json.dumps(
                [
                    {
                        "request_id": "req-0",
                        "prompt": "a b c d u v",
                        "input_len": 6,
                        "output_len": 2,
                    },
                    {
                        "request_id": "req-1",
                        "prompt": "a b c d x y",
                        "input_len": 6,
                        "output_len": 2,
                    },
                    {
                        "request_id": "req-2",
                        "prompt": "a b c d m n",
                        "input_len": 6,
                        "output_len": 2,
                    },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "routeinfra.benchmark.harness.get_engine_class",
        lambda _framework: DummyHybridBenchmarkEngine,
    )
    monkeypatch.setattr(
        "routeinfra.benchmark.harness.git_metadata",
        lambda: {
            "git_commit": "deadbeef",
            "git_branch": "main",
            "git_dirty": False,
        },
    )

    case = BenchmarkCase(
        name="mock_remote_hybrid_timeout_case",
        model_path="dummy-model",
        dataset_path=str(dataset_path),
        framework="fusion_infer",
        preset="remote_hybrid",
        batch_size=1,
        cache_policy="remote_hybrid",
        schedule_policy="fifo",
        remote_kv_endpoint="mock://benchmark-hybrid-timeout?mode_sequence=hit,timeout&matched_len=4&effective_len_sequence=4,0&num_layers=2&num_kv_heads=2&head_size=4&device=cpu",
    )
    record = run_benchmark_case(case)

    assert record["metrics"]["request_count"] == 3
    assert record["metrics"]["prefetch_attempt_count"] == 3
    assert record["metrics"]["prefetch_timeout_count"] == 2
    assert record["metrics"]["avg_matched_tokens"] == 4.0
    assert record["metrics"]["avg_effective_cache_hit_tokens"] == 4.0


def test_run_benchmark_case_supports_mock_remote_local_only_hit_metrics(tmp_path, monkeypatch):
    dataset_path = tmp_path / "shared_local_only.json"
    dataset_path.write_text(
        json.dumps(
            [
                {
                    "request_id": "req-0",
                    "prompt": "Hello world benchmark test alpha beta",
                    "input_len": 6,
                    "output_len": 2,
                },
                {
                    "request_id": "req-1",
                    "prompt": "Hello world benchmark test alpha gamma",
                    "input_len": 6,
                    "output_len": 2,
                },
                {
                    "request_id": "req-2",
                    "prompt": "Hello world benchmark test beta gamma",
                    "input_len": 6,
                    "output_len": 2,
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "routeinfra.benchmark.harness.get_engine_class",
        lambda _framework: DummyHybridBenchmarkEngine,
    )
    monkeypatch.setattr(
        "routeinfra.benchmark.harness.git_metadata",
        lambda: {
            "git_commit": "deadbeef",
            "git_branch": "main",
            "git_dirty": False,
        },
    )

    case = BenchmarkCase(
        name="mock_remote_local_only_case",
        model_path="dummy-model",
        dataset_path=str(dataset_path),
        framework="fusion_infer",
        preset="remote_hybrid",
        batch_size=1,
        cache_policy="remote_hybrid",
        schedule_policy="fifo",
        remote_kv_endpoint="mock://benchmark-hybrid-local-only?mode=miss&num_layers=2&num_kv_heads=2&head_size=4&device=cpu",
    )
    record = run_benchmark_case(case)

    assert record["provenance"]["warmup_applied"] is True
    assert record["metrics"]["request_count"] == 3
    assert record["metrics"]["prefetch_attempt_count"] == 0
    assert record["metrics"]["prefetch_timeout_count"] == 0
    assert record["metrics"]["avg_matched_tokens"] == 4.0
    assert record["metrics"]["avg_effective_cache_hit_tokens"] == 4.0


def test_run_benchmark_case_supports_mock_remote_mixed_partial_timeout_metrics(tmp_path, monkeypatch):
    dataset_path = tmp_path / "shared_mixed.json"
    dataset_path.write_text(
        json.dumps(
                [
                    {
                        "request_id": "req-0",
                        "prompt": "a b c d u v",
                        "input_len": 6,
                        "output_len": 2,
                    },
                    {
                        "request_id": "req-1",
                        "prompt": "a b c d x y",
                        "input_len": 6,
                        "output_len": 2,
                    },
                    {
                        "request_id": "req-2",
                        "prompt": "a b c d m n",
                        "input_len": 6,
                        "output_len": 2,
                    },
                    {
                        "request_id": "req-3",
                        "prompt": "a b c d p q",
                        "input_len": 6,
                        "output_len": 2,
                    },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "routeinfra.benchmark.harness.get_engine_class",
        lambda _framework: DummyHybridBenchmarkEngine,
    )
    monkeypatch.setattr(
        "routeinfra.benchmark.harness.git_metadata",
        lambda: {
            "git_commit": "deadbeef",
            "git_branch": "main",
            "git_dirty": False,
        },
    )

    case = BenchmarkCase(
        name="mock_remote_hybrid_mixed_partial_timeout_case",
        model_path="dummy-model",
        dataset_path=str(dataset_path),
        framework="fusion_infer",
        preset="remote_hybrid",
        batch_size=1,
        cache_policy="remote_hybrid",
        schedule_policy="fifo",
        remote_kv_endpoint="mock://benchmark-hybrid-mixed?mode_sequence=partial,timeout&matched_len=4&effective_len_sequence=2,0&num_layers=2&num_kv_heads=2&head_size=4&device=cpu",
    )
    record = run_benchmark_case(case)

    assert record["metrics"]["request_count"] == 4
    assert record["metrics"]["prefetch_attempt_count"] == 4
    assert record["metrics"]["prefetch_timeout_count"] == 3
    assert record["metrics"]["avg_matched_tokens"] == 4.0
    assert record["metrics"]["avg_effective_cache_hit_tokens"] == 2.0
