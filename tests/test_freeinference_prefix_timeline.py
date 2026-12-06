import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_freeinference_prefix_timeline import (  # noqa: E402
    common_prefix_blocks,
    root_workflow_map,
    summarize_transitions,
)


def test_root_workflow_mapping_groups_nested_sessions():
    sessions = [
        {"session_id": "root", "parent_session_id": None},
        {"session_id": "child", "parent_session_id": "root"},
        {"session_id": "grandchild", "parent_session_id": "child"},
        {"session_id": "other", "parent_session_id": None},
    ]
    assert root_workflow_map(sessions) == {
        "root": "root",
        "child": "root",
        "grandchild": "root",
        "other": "other",
    }


def test_root_workflow_mapping_rejects_cycles_and_duplicate_ids():
    with pytest.raises(ValueError, match="cycle"):
        root_workflow_map([
            {"session_id": "a", "parent_session_id": "b"},
            {"session_id": "b", "parent_session_id": "a"},
        ])
    with pytest.raises(ValueError, match="not unique"):
        root_workflow_map([
            {"session_id": "a", "parent_session_id": None},
            {"session_id": "a", "parent_session_id": None},
        ])


def test_common_prefix_is_exact_and_stops_at_first_mismatch():
    assert common_prefix_blocks([1, 2, 3], [1, 2, 4, 5]) == 2
    assert common_prefix_blocks([1], [2]) == 0


def test_summary_uses_workflow_clusters_and_does_not_claim_cache_hits():
    transitions = [
        {
            "workflow": "w1",
            "trigger": "tool",
            "gap_ms": 100,
            "shared_prefix_blocks": 2,
            "shared_prefix_tokens": 32,
            "input_tokens_tiktoken": 64,
        },
        {
            "workflow": "w1",
            "trigger": "tool",
            "gap_ms": 2_000,
            "shared_prefix_blocks": 0,
            "shared_prefix_tokens": 0,
            "input_tokens_tiktoken": 64,
        },
        {
            "workflow": "w2",
            "trigger": "tool",
            "gap_ms": 500,
            "shared_prefix_blocks": 1,
            "shared_prefix_tokens": 16,
            "input_tokens_tiktoken": 32,
        },
    ]
    result = summarize_transitions(transitions, resamples=100, seed=7)
    tool = result["tool"]
    assert tool["transitions"] == 3
    assert tool["workflow_clusters"] == 2
    assert tool["gap_ms"]["within_horizon"]["1000"]["count"] == 2
    assert tool["shared_prefix"]["zero_prefix_fraction"] == pytest.approx(1 / 3)
    assert tool["shared_prefix"]["next_prompt_token_coverage"] == pytest.approx(48 / 160)
    assert len(tool["shared_prefix"]["prompt_token_coverage_ci95_by_workflow"]) == 2


def test_overlapping_adjacent_requests_are_not_mislabeled_as_zero_wait():
    result = summarize_transitions(
        [
            {
                "workflow": "w1",
                "trigger": "tool",
                "gap_ms": -25,
                "shared_prefix_blocks": 2,
                "shared_prefix_tokens": 32,
                "input_tokens_tiktoken": 64,
            },
            {
                "workflow": "w2",
                "trigger": "tool",
                "gap_ms": 500,
                "shared_prefix_blocks": 1,
                "shared_prefix_tokens": 16,
                "input_tokens_tiktoken": 32,
            },
        ],
        resamples=100,
        seed=9,
    )["tool"]

    assert result["overlapping_transition_count"] == 1
    assert result["gap_ms"]["nonoverlap_transition_count"] == 1
    assert result["gap_ms"]["within_horizon"]["1000"]["count"] == 1
    assert result["gap_ms"]["within_horizon"]["1000"]["fraction_of_all_transitions"] == 0.5
    assert result["gap_ms"]["signed_start_minus_previous_end_ms"]["minimum"] == -25
