#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Audit trace-recorded tool waits without treating them as KV hit evidence."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from run_edge_agentic_replay_smoke import REVISION, TRACE_SHA, TRAJECTORY


HORIZONS_MS = (100, 250, 500, 1_000, 2_000, 5_000, 15_000, 60_000)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def nearest_rank(values, quantile):
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index]


def summarize(rows, protocol, replay_sha256, audit):
    if protocol.get("kind") != "noncompliant_single_trajectory_performance_smoke":
        raise ValueError("input is not the pinned single-trajectory smoke artifact")
    if protocol.get("upstream_revision") != REVISION:
        raise ValueError("upstream revision does not match the pinned trace source")
    if protocol.get("original_trace_sha256") != TRACE_SHA:
        raise ValueError("original trace digest does not match the pinned source")
    if protocol.get("trajectory") != TRAJECTORY:
        raise ValueError("trajectory does not match the pinned audit target")
    if protocol.get("replay_trace_sha256") != replay_sha256:
        raise ValueError("replay trace digest mismatch")
    if not audit.get("request_event_gate_pass"):
        raise ValueError("replay request-event gate did not pass")

    roles = [row.get("role") for row in rows]
    tool_indices = [i for i, role in enumerate(roles) if role == "tool"]
    if not tool_indices:
        raise ValueError("trace contains no tool turns")
    if any(i == 0 or i + 1 >= len(rows)
           or roles[i - 1] != "assistant" or roles[i + 1] != "assistant"
           for i in tool_indices):
        raise ValueError("tool turns are not bounded by assistant turns")

    waits = []
    observed_by_turn = {row["turn"]: row for row in audit.get("tool_waits", [])}
    for index in tool_indices:
        row = rows[index]
        wait_s = row.get("delay_seconds")
        if not isinstance(wait_s, (int, float)) or not math.isfinite(wait_s) or wait_s < 0:
            raise ValueError(f"invalid trace-recorded delay at turn {row.get('turn')}")
        measured = observed_by_turn.get(row.get("turn"))
        if measured is None or abs(measured["recorded_s"] - wait_s) > 1e-9:
            raise ValueError(f"replay audit does not cover tool turn {row.get('turn')}")
        waits.append({
            "turn": row.get("turn"),
            "recorded_tool_delay_ms": wait_s * 1_000,
            "observed_release_gap_ms": measured["observed_gap_s"] * 1_000,
            "followed_by_assistant_generation": True,
        })

    wait_ms = [row["recorded_tool_delay_ms"] for row in waits]
    return {
        "schema_version": "routeinfra.continuation-prevalence-audit.v1",
        "source": {
            "benchmark": "MLCommons Edge Agentic",
            "upstream_revision": REVISION,
            "original_trace_sha256": TRACE_SHA,
            "replay_trace_sha256": replay_sha256,
            "trajectory_id": TRAJECTORY,
        },
        "scope": {
            "workflow_clusters": 1,
            "recorded_rows": len(rows),
            "recorded_tool_turns": len(tool_indices),
            "request_event_gate_pass": True,
            "tool_result_followed_by_assistant_generation": len(waits),
        },
        "trace_recorded_tool_waits": {
            "unit": "milliseconds",
            "sum_ms": sum(wait_ms),
            "median_ms": median(wait_ms),
            "p90_nearest_rank_ms": nearest_rank(wait_ms, 0.9),
            "max_ms": max(wait_ms),
            "within_horizon": {
                str(horizon): {
                    "count": sum(value <= horizon for value in wait_ms),
                    "fraction": sum(value <= horizon for value in wait_ms) / len(wait_ms),
                }
                for horizon in HORIZONS_MS
            },
            "events": waits,
        },
        "inferential_status": {
            "population_continuation_prevalence": None,
            "confidence_interval": None,
            "reason": (
                "Only one workflow family is present; repeated runs of this same "
                "trace are not independent samples."
            ),
        },
        "kv_evidence": {
            "prefix_block_identity_present": False,
            "eviction_events_present": False,
            "observed_cache_hits_present": False,
            "return_before_competing_victim_present": False,
            "retention_policy_threshold_selected": False,
            "reason": (
                "This artifact audits workflow timing only. Tool-wait duration and "
                "a following generation do not establish KV residency, eviction, "
                "or a displaced prefix returning before another continuation."
            ),
        },
        "privacy": {
            "raw_prompt_or_tool_content_copied": False,
            "session_identifiers_emitted": False,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    trace_path = run_dir / "trajectory.jsonl"
    protocol_path = run_dir / "protocol.json"
    audit_path = run_dir / "audit.json"
    rows = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    result = summarize(rows, protocol, sha256_file(trace_path), audit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    waits = result["trace_recorded_tool_waits"]
    print(
        "Single-workflow descriptive audit only: "
        f"{result['scope']['recorded_tool_turns']} tool waits, "
        f"median {waits['median_ms']:.3f} ms, "
        f"p90 {waits['p90_nearest_rank_ms']:.3f} ms. "
        "No population prevalence or KV retention threshold is inferred."
    )


if __name__ == "__main__":
    main()
