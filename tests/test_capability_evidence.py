from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from routeinfra.adapters import CommandRuntimeAdapter, RuntimeProbeState
from routeinfra.contracts import (
    CapabilityReceipt,
    CapabilityState,
    ExecutionProfile,
    FailureCode,
    ModelVariant,
)
from routeinfra.evidence import inspect_model_artifact
from routeinfra.store import SQLiteStateStore


ROOT = Path(__file__).resolve().parent.parent


def _variant() -> ModelVariant:
    return ModelVariant(
        variant_id="tiny-gpt2",
        model_id="tiny-gpt2",
        revision="local",
        tokenizer_digest="tok",
        weight_digest="weights",
        architecture="gpt2",
        dtype="float32",
        model_group="test",
    )


def test_model_artifact_inspection_rejects_missing_index_shards() -> None:
    complete = inspect_model_artifact(ROOT / ".ci_tiny_model")
    incomplete = inspect_model_artifact(ROOT / "model_path/DeepSeek-R1-Distill-Qwen-7B")

    assert complete.complete
    assert complete.weight_digest
    assert not incomplete.complete
    assert incomplete.failure_code is FailureCode.MODEL_ARTIFACT_INCOMPLETE
    assert incomplete.missing_files


def test_sqlite_store_round_trips_exact_model_and_capability_identity(tmp_path) -> None:
    store = SQLiteStateStore(tmp_path / "routeinfra.db")
    variant = _variant()
    profile = ExecutionProfile(
        profile_id="fusion-cpu",
        engine="fusion_infer",
        backend="torch",
        device_kind="cpu",
    )
    now = datetime(2026, 8, 27, tzinfo=timezone.utc)
    receipt = CapabilityReceipt.create(
        node_id="node-a",
        state=CapabilityState.VERIFIED,
        runtime_version="0.1.0",
        runtime_fingerprint="fusion:0.1.0",
        device_fingerprint="cpu:test",
        model=variant,
        profile=profile,
        checks={"load": True, "generate": True},
        issued_at=now,
        valid_for=timedelta(hours=1),
    )

    store.register_model(variant)
    store.put_capability(receipt)

    assert store.get_model("tiny-gpt2") == variant
    loaded = store.list_capabilities(node_id="node-a")
    assert len(loaded) == 1
    assert loaded[0].model == variant
    assert loaded[0].profile == profile
    assert loaded[0].is_valid_at(now + timedelta(minutes=1))


def test_command_probe_requires_successful_process_execution() -> None:
    healthy = CommandRuntimeAdapter(
        name="healthy",
        probe_command=[sys.executable, "-c", "print('runtime 1.0')"],
    ).probe()
    broken = CommandRuntimeAdapter(
        name="broken",
        probe_command=[
            sys.executable,
            "-c",
            "import sys; print('undefined symbol: c10::cuda::SetDevice', file=sys.stderr); sys.exit(1)",
        ],
    ).probe()

    assert healthy.state is RuntimeProbeState.EXECUTABLE
    assert broken.state is RuntimeProbeState.UNAVAILABLE
    assert broken.failure_code is FailureCode.RUNTIME_ABI_MISMATCH
