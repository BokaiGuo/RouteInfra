# SPDX-License-Identifier: Apache-2.0
"""Tests for real-evidence dataset templates."""

from __future__ import annotations

from pathlib import Path

from routeinfra.core.data import load_requests_from_file


def test_real_remote_hybrid_template_loads():
    path = Path("data/templates/real_remote_hybrid.dataset.jsonl")
    requests = load_requests_from_file(path)

    assert len(requests) == 4
    assert all(req.metadata["profile"] == "real_remote_hybrid" for req in requests)
    assert all(req.metadata["metadata"]["profile"] == "real_remote_hybrid" for req in requests)
    assert requests[0].metadata["scope"] == requests[1].metadata["scope"]
    assert requests[0].metadata["metadata"]["scope"] == requests[1].metadata["metadata"]["scope"]


def test_real_multi_gpu_template_loads():
    path = Path("data/templates/real_multi_gpu.dataset.jsonl")
    requests = load_requests_from_file(path)

    assert len(requests) == 8
    assert all(req.metadata["profile"] == "real_multi_gpu" for req in requests)
    assert all(req.metadata["metadata"]["profile"] == "real_multi_gpu" for req in requests)
    assert {req.metadata["metadata"]["workload_bucket"] for req in requests} >= {"short", "medium", "long"}


def test_real_long_context_template_loads():
    path = Path("data/templates/real_long_context.dataset.jsonl")
    requests = load_requests_from_file(path)

    assert len(requests) == 4
    assert all(req.metadata["profile"] == "real_long_context" for req in requests)
    assert all(req.metadata["metadata"]["profile"] == "real_long_context" for req in requests)
    assert max(req.input_len for req in requests) >= 8192
