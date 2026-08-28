# SPDX-License-Identifier: Apache-2.0
"""Tests for FlexKV namespace alignment between benchmark and warmup paths."""

from __future__ import annotations

import numpy as np

from routeinfra.core.data import load_requests_from_file
from routeinfra.fusion_infer.kv_controller.remote_kv import RemoteKVAdapter
from scripts.warm_real_remote_cache import _build_payload


class DummyFlexKVClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def get_match(self, token_ids, token_mask, layer_granularity=-1, namespace=None):
        self.calls.append(
            {
                "token_ids": token_ids.tolist() if hasattr(token_ids, "tolist") else list(token_ids),
                "token_mask": token_mask,
                "layer_granularity": layer_granularity,
                "namespace": namespace,
            }
        )
        return 7, np.array([True, True, False, False], dtype=bool)


def test_load_requests_from_file_flattens_nested_metadata():
    requests = load_requests_from_file("data/templates/real_remote_hybrid.dataset.jsonl")

    assert requests[0].metadata["profile"] == "real_remote_hybrid"
    assert requests[0].metadata["scope"] == "tenant-a/session-001"


def test_remote_kv_adapter_maps_scope_to_namespace():
    adapter = RemoteKVAdapter(endpoint="", stub_mode=True)
    adapter.stub_mode = False
    adapter._client = DummyFlexKVClient()

    plan = adapter.match("tenant-a/session-001", [1, 2, 3, 4])

    assert plan.matched_len == 2
    assert adapter._client.calls[0]["namespace"] == ["tenant-a/session-001"]


def test_warmup_payload_uses_raw_prompt_and_cache_salt_for_completions():
    payload = _build_payload(
        mode="completions",
        model="tinyllama-1.1b-chat",
        prompt="alpha beta gamma",
        max_tokens=1,
        cache_salt="tenant-a/session-001",
    )

    assert payload["prompt"] == "alpha beta gamma"
    assert payload["cache_salt"] == "tenant-a/session-001"
    assert "messages" not in payload
