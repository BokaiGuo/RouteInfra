# SPDX-License-Identifier: Apache-2.0
"""Tests for the reusable benchmark safety gate script."""

from __future__ import annotations

import subprocess

import pytest

from scripts.run_benchmark_safety_gates import run_safety_gates


def test_run_safety_gates_runs_both_expected_failure_checks(tmp_path, monkeypatch):
    calls: list[list[str]] = []

    def _fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        if "--config" in cmd:
            return subprocess.CompletedProcess(cmd, 1, "", "benchmark case produced dummy result")
        return subprocess.CompletedProcess(cmd, 1, "", "远程 KV 初始化失败并进入 stub 模式")

    monkeypatch.setattr("scripts.run_benchmark_safety_gates.subprocess.run", _fake_run)

    run_safety_gates(
        model_path="/tmp/model",
        dataset_path="data/benchmark_smoke_shared.json",
        output_root=tmp_path / "safety",
        env={},
    )

    assert len(calls) == 2
    assert "--config" in calls[0]
    assert "--remote-kv-endpoint" in calls[1]


def test_run_safety_gates_fails_on_unexpected_success(tmp_path, monkeypatch):
    def _fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, "ok", "")

    monkeypatch.setattr("scripts.run_benchmark_safety_gates.subprocess.run", _fake_run)

    with pytest.raises(RuntimeError, match="unexpectedly succeeded"):
        run_safety_gates(
            model_path="/tmp/model",
            dataset_path="data/benchmark_smoke_shared.json",
            output_root=tmp_path / "safety",
            env={},
        )


def test_run_safety_gates_fails_on_unexpected_error_message(tmp_path, monkeypatch):
    def _fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, "", "some other failure")

    monkeypatch.setattr("scripts.run_benchmark_safety_gates.subprocess.run", _fake_run)

    with pytest.raises(RuntimeError, match="unexpected output"):
        run_safety_gates(
            model_path="/tmp/model",
            dataset_path="data/benchmark_smoke_shared.json",
            output_root=tmp_path / "safety",
            env={},
        )
