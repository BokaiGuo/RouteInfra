#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Audit observed continuation gaps and shared prefix blocks in FreeInference tables.

This is a workload-timeline audit, not a capacity-limited cache simulator. It
does not infer cache hits, evictions, or the return time of a displaced prefix.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import median

import pyarrow.parquet as parquet


BLOCK_TOKENS = 16
HORIZONS_MS = (100, 250, 500, 1_000, 2_000, 5_000, 15_000, 60_000)
REQUEST_COLUMNS = (
    "session_id",
    "step",
    "start_ms",
    "end_ms",
    "step_trigger",
    "role_tokens",
    "block_ids",
)
SESSION_COLUMNS = ("session_id", "parent_session_id")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def nearest_rank(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(quantile * len(ordered)) - 1)]


def root_workflow_map(sessions: list[dict]) -> dict[str, str]:
    parents = {row["session_id"]: row.get("parent_session_id") for row in sessions}
    if len(parents) != len(sessions):
        raise ValueError("session_id is not unique in sessions table")

    roots: dict[str, str] = {}
    for session_id in parents:
        node = session_id
        seen = set()
        while node in parents and parents[node] is not None:
            if node in seen:
                raise ValueError("cycle detected in session parent lineage")
            seen.add(node)
            node = parents[node]
        if node in seen:
            raise ValueError("cycle detected in session parent lineage")
        roots[session_id] = node
    return roots


def common_prefix_blocks(left: list[int], right: list[int]) -> int:
    count = 0
    for left_id, right_id in zip(left, right):
        if left_id != right_id:
            break
        count += 1
    return count


def _cluster_bootstrap_ratio(
    workflow_sums: dict[str, tuple[float, float]],
    *,
    resamples: int,
    seed: int,
) -> dict:
    workflow_ids = sorted(workflow_sums)
    if not workflow_ids:
        return {"workflow_clusters": 0, "ci95": None}
    if resamples <= 0:
        raise ValueError("bootstrap resamples must be positive")

    rng = random.Random(seed)
    estimates = []
    for _ in range(resamples):
        numerator = 0.0
        denominator = 0.0
        for _ in workflow_ids:
            selected = workflow_sums[rng.choice(workflow_ids)]
            numerator += selected[0]
            denominator += selected[1]
        if denominator > 0:
            value = numerator / denominator
            if math.isfinite(value):
                estimates.append(value)
    return {
        "workflow_clusters": len(workflow_ids),
        "ci95": (
            [nearest_rank(estimates, 0.025), nearest_rank(estimates, 0.975)]
            if estimates
            else None
        ),
        "resamples": resamples,
        "seed": seed,
    }


def _ratio_with_prefix(rows: list[dict]) -> float | None:
    valid = [
        row
        for row in rows
        if row["input_tokens_tiktoken"] and row["input_tokens_tiktoken"] > 0
    ]
    if not valid:
        return None
    return sum(
        min(row["shared_prefix_tokens"], row["input_tokens_tiktoken"])
        for row in valid
    ) / sum(row["input_tokens_tiktoken"] for row in valid)


def summarize_transitions(
    transitions: list[dict],
    *,
    resamples: int = 2_000,
    seed: int = 20_261_206,
) -> dict:
    by_trigger: dict[str, list[dict]] = defaultdict(list)
    for row in transitions:
        by_trigger[row["trigger"]].append(row)

    result = {}
    for trigger, rows in sorted(by_trigger.items()):
        gaps = [row["gap_ms"] for row in rows]
        shared_blocks = [row["shared_prefix_blocks"] for row in rows]
        shared_tokens = [row["shared_prefix_tokens"] for row in rows]
        valid_prompt = [row for row in rows if row["input_tokens_tiktoken"] > 0]
        nonoverlap_gaps = [value for value in gaps if value >= 0]
        overlap_count = sum(value < 0 for value in gaps)
        cluster_sums: dict[str, dict[str, float]] = defaultdict(
            lambda: {
                "transitions": 0.0,
                "short_nonoverlap": 0.0,
                "positive_prefix": 0.0,
                "shared_tokens": 0.0,
                "prompt_tokens": 0.0,
            }
        )
        for row in rows:
            aggregate = cluster_sums[row["workflow"]]
            aggregate["transitions"] += 1
            aggregate["short_nonoverlap"] += int(0 <= row["gap_ms"] <= 1_000)
            aggregate["positive_prefix"] += int(row["shared_prefix_blocks"] > 0)
            aggregate["shared_tokens"] += min(
                row["shared_prefix_tokens"], row["input_tokens_tiktoken"]
            )
            aggregate["prompt_tokens"] += row["input_tokens_tiktoken"]

        def sums(numerator_key: str, denominator_key: str) -> dict[str, tuple[float, float]]:
            return {
                workflow: (values[numerator_key], values[denominator_key])
                for workflow, values in cluster_sums.items()
            }

        result[trigger] = {
            "transitions": len(rows),
            "workflow_clusters": len({row["workflow"] for row in rows}),
            "overlapping_transition_count": overlap_count,
            "overlapping_transition_fraction": overlap_count / len(rows),
            "gap_ms": {
                "nonoverlap_transition_count": len(nonoverlap_gaps),
                "median": median(nonoverlap_gaps) if nonoverlap_gaps else None,
                "p90_nearest_rank": nearest_rank(nonoverlap_gaps, 0.9),
                "p99_nearest_rank": nearest_rank(nonoverlap_gaps, 0.99),
                "within_horizon": {
                    str(horizon): {
                        "count": sum(0 <= value <= horizon for value in gaps),
                        "fraction_of_all_transitions": sum(
                            0 <= value <= horizon for value in gaps
                        ) / len(gaps),
                        "fraction_of_nonoverlap_transitions": (
                            sum(0 <= value <= horizon for value in gaps) / len(nonoverlap_gaps)
                            if nonoverlap_gaps
                            else None
                        ),
                    }
                    for horizon in HORIZONS_MS
                },
                "signed_start_minus_previous_end_ms": {
                    "median": median(gaps),
                    "p10_nearest_rank": nearest_rank(gaps, 0.1),
                    "minimum": min(gaps),
                },
                "fraction_at_most_1s_ci95_by_workflow": _cluster_bootstrap_ratio(
                    sums("short_nonoverlap", "transitions"),
                    resamples=resamples,
                    seed=seed,
                )["ci95"],
            },
            "shared_prefix": {
                "block_tokens": BLOCK_TOKENS,
                "median_blocks": median(shared_blocks),
                "median_tokens": median(shared_tokens),
                "zero_prefix_fraction": sum(value == 0 for value in shared_blocks) / len(rows),
                "next_prompt_token_coverage": _ratio_with_prefix(rows),
                "prompt_token_coverage_rows": len(valid_prompt),
                "fraction_with_shared_prefix_ci95_by_workflow": _cluster_bootstrap_ratio(
                    sums("positive_prefix", "transitions"),
                    resamples=resamples,
                    seed=seed + 1,
                )["ci95"],
                "prompt_token_coverage_ci95_by_workflow": _cluster_bootstrap_ratio(
                    sums("shared_tokens", "prompt_tokens"),
                    resamples=resamples,
                    seed=seed + 2,
                )["ci95"],
            },
        }
    return result


def audit_release_week(
    week_directory: Path,
    *,
    source_revision: str,
    resamples: int = 2_000,
    seed: int = 20_261_206,
) -> dict:
    week_directory = week_directory.resolve()
    manifest_path = week_directory / "manifest.json"
    tables_path = week_directory / "tables.json"
    sessions_path = week_directory / "sessions.parquet"
    requests_path = week_directory / "requests.parquet"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tables = json.loads(tables_path.read_text(encoding="utf-8"))

    if manifest.get("format_version") != 1:
        raise ValueError("unsupported FreeInference release format")
    if manifest.get("block_tokens") != BLOCK_TOKENS:
        raise ValueError("release block size does not match this audit")
    if manifest.get("tokenizer") != "o200k_base":
        raise ValueError("release tokenizer does not match this audit")
    if manifest.get("week") != week_directory.name:
        raise ValueError("week directory does not match manifest")
    manifest_sha = sha256_file(manifest_path)
    if tables.get("manifest_sha256") != manifest_sha:
        raise ValueError("tables were not generated from this manifest")
    for path in (sessions_path, requests_path):
        facts = tables.get("files", {}).get(path.name)
        if not facts or facts.get("sha256") != sha256_file(path):
            raise ValueError(f"{path.name} does not match tables.json")

    session_table = parquet.read_table(sessions_path, columns=list(SESSION_COLUMNS))
    sessions = session_table.to_pylist()
    roots = root_workflow_map(sessions)

    transitions = []
    previous = None
    request_count = 0
    last_order_key = None
    for batch in parquet.ParquetFile(requests_path).iter_batches(
        columns=list(REQUEST_COLUMNS), batch_size=256
    ):
        for row in batch.to_pylist():
            request_count += 1
            session_id = row["session_id"]
            if session_id not in roots:
                raise ValueError("request references a session missing from sessions.parquet")
            if row["block_ids"] is None or row["role_tokens"] is None:
                raise ValueError("request lacks block identity or tokenized role counts")
            role_tokens = row["role_tokens"]
            if any(value is None or value < 0 for value in role_tokens.values()):
                raise ValueError("request has invalid tiktoken role counts")
            row["input_tokens_tiktoken"] = sum(role_tokens.values())
            if row["start_ms"] is None or row["end_ms"] is None:
                raise ValueError("request lacks timing")
            order_key = (session_id, row["step"])
            if last_order_key is not None and order_key < last_order_key:
                raise ValueError("requests table is not sorted by session_id and step")
            if last_order_key == order_key:
                raise ValueError(f"duplicate step in session {session_id}")
            if previous is not None and previous["session_id"] == session_id:
                if row["step"] == previous["step"] + 1:
                    gap_ms = row["start_ms"] - previous["end_ms"]
                    shared_blocks = common_prefix_blocks(
                        previous["block_ids"], row["block_ids"]
                    )
                    shared_tokens = min(
                        shared_blocks * BLOCK_TOKENS,
                        previous["input_tokens_tiktoken"],
                        row["input_tokens_tiktoken"],
                    )
                    transitions.append(
                        {
                            "workflow": roots[session_id],
                            "trigger": row["step_trigger"] or "unknown",
                            "gap_ms": gap_ms,
                            "shared_prefix_blocks": shared_blocks,
                            "shared_prefix_tokens": shared_tokens,
                            "input_tokens_tiktoken": row["input_tokens_tiktoken"],
                        }
                    )
            previous = row
            last_order_key = order_key

    return {
        "schema_version": "routeinfra.freeinference-prefix-timeline.v1",
        "source": {
            "dataset": "harvardMadsys/freeinference_agentic_trace",
            "dataset_revision": source_revision,
            "week": manifest["week"],
            "tokenizer": manifest["tokenizer"],
            "block_tokens": manifest["block_tokens"],
            "manifest_sha256": manifest_sha,
            "requests_sha256": sha256_file(requests_path),
            "sessions_sha256": sha256_file(sessions_path),
            "license": "CC-BY-4.0",
        },
        "scope": {
            "sessions": len(sessions),
            "root_workflow_clusters": len(set(roots.values())),
            "requests": request_count,
            "adjacent_same_session_transitions": len(transitions),
            "nested_sessions": sum(row.get("parent_session_id") is not None for row in sessions),
        },
        "by_next_request_trigger": summarize_transitions(
            transitions, resamples=resamples, seed=seed
        ),
        "inferential_limits": {
            "population_prevalence": None,
            "finite_capacity_eviction_replayed": False,
            "observed_cache_hits_available": False,
            "displaced_prefix_return_before_target_resume_estimated": False,
            "reason": (
                "This audit measures recorded adjacent-request gaps and exact shared block-prefix "
                "identity. It does not replay a finite cache capacity or observe eviction events."
            ),
        },
        "privacy": {
            "raw_prompts_emitted": False,
            "block_ids_emitted": False,
            "session_or_user_ids_emitted": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--week", action="append", required=True, help="release week folder name")
    parser.add_argument("--source-revision", required=True, help="pinned dataset repository revision")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=20_261_206)
    args = parser.parse_args()

    results = [
        audit_release_week(
            args.release_dir / week,
            source_revision=args.source_revision,
            resamples=args.bootstrap_resamples,
            seed=args.seed,
        )
        for week in args.week
    ]
    payload = results[0] if len(results) == 1 else {
        "schema_version": "routeinfra.freeinference-prefix-timeline-cohort.v1",
        "weeks": results,
        "inferential_limits": {
            "finite_capacity_eviction_replayed": False,
            "displaced_prefix_return_before_target_resume_estimated": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        "FreeInference timeline audit written; it reports observed continuation gaps "
        "and shared-prefix identity only, not cache hits or eviction outcomes."
    )


if __name__ == "__main__":
    main()
