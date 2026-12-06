import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_edge_agentic_continuation_prevalence import summarize
from run_edge_agentic_replay_smoke import REVISION, TRACE_SHA, TRAJECTORY


def fixture():
    rows = [
        {"role": "user", "turn": 1},
        {"role": "assistant", "turn": 2},
        {"role": "tool", "turn": 3, "delay_seconds": 0.1},
        {"role": "assistant", "turn": 4},
        {"role": "tool", "turn": 5, "delay_seconds": 2.0},
        {"role": "assistant", "turn": 6},
    ]
    replay_hash = hashlib.sha256(b"trace").hexdigest()
    protocol = {
        "kind": "noncompliant_single_trajectory_performance_smoke",
        "upstream_revision": REVISION,
        "original_trace_sha256": TRACE_SHA,
        "trajectory": TRAJECTORY,
        "replay_trace_sha256": replay_hash,
    }
    audit = {
        "request_event_gate_pass": True,
        "tool_waits": [
            {"turn": 3, "recorded_s": 0.1, "observed_gap_s": 0.101},
            {"turn": 5, "recorded_s": 2.0, "observed_gap_s": 2.001},
        ],
    }
    return rows, protocol, replay_hash, audit


def test_audit_reports_trace_wait_distribution_but_not_population_or_kv_prevalence():
    rows, protocol, replay_hash, audit = fixture()
    result = summarize(rows, protocol, replay_hash, audit)
    assert result["scope"]["workflow_clusters"] == 1
    assert result["scope"]["recorded_tool_turns"] == 2
    assert result["trace_recorded_tool_waits"]["within_horizon"]["100"]["count"] == 1
    assert result["trace_recorded_tool_waits"]["median_ms"] == 1_050
    assert result["inferential_status"]["population_continuation_prevalence"] is None
    assert result["kv_evidence"]["eviction_events_present"] is False
    assert "session_identifiers_emitted" in result["privacy"]


def test_audit_fails_closed_when_tool_wait_has_no_following_generation():
    rows, protocol, replay_hash, audit = fixture()
    rows[-1]["role"] = "tool"
    with pytest.raises(ValueError, match="bounded by assistant"):
        summarize(rows, protocol, replay_hash, audit)


def test_audit_rejects_wrong_source_digest_or_uncovered_wait():
    rows, protocol, replay_hash, audit = fixture()
    protocol["original_trace_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="original trace digest"):
        summarize(rows, protocol, replay_hash, audit)
    rows, protocol, replay_hash, audit = fixture()
    audit["tool_waits"].pop()
    with pytest.raises(ValueError, match="does not cover"):
        summarize(rows, protocol, replay_hash, audit)
