#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run explicitly model-only, capacity-limited block LRU/LFU trace replays.

This is a sensitivity model for screening workload states. It is not an
implementation of SGLang's radix-tree leaf LRU and cannot report live cache
hits, transfers, or eviction events.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict, defaultdict
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as parquet

from audit_freeinference_prefix_timeline import common_prefix_blocks, root_workflow_map


BLOCK_TOKENS = 16
SESSION_COLUMNS = ("session_id", "user_id", "parent_session_id")
REQUEST_COLUMNS = (
    "session_id",
    "step",
    "start_ms",
    "end_ms",
    "step_trigger",
    "model",
    "provider",
    "role_tokens",
    "block_ids",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_scoped_requests(
    week_directory: Path, *, source_revision: str, max_prompt_tokens: int
) -> tuple[dict, list[dict]]:
    """Load every eligible request, keeping account/model/provider cache scopes apart."""
    week_directory = week_directory.resolve()
    manifest_path = week_directory / "manifest.json"
    tables_path = week_directory / "tables.json"
    requests_path = week_directory / "requests.parquet"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tables = json.loads(tables_path.read_text(encoding="utf-8"))
    if manifest.get("format_version") != 1 or manifest.get("block_tokens") != BLOCK_TOKENS:
        raise ValueError(f"{week_directory.name}: unsupported release format or block size")
    if manifest.get("tokenizer") != "o200k_base" or manifest.get("week") != week_directory.name:
        raise ValueError(f"{week_directory.name}: tokenizer or week metadata mismatch")
    manifest_sha = _sha256(manifest_path)
    if tables.get("manifest_sha256") != manifest_sha:
        raise ValueError(f"{week_directory.name}: tables manifest hash mismatch")
    for filename in ("sessions.parquet", "requests.parquet"):
        file_facts = tables.get("files", {}).get(filename)
        if not file_facts or file_facts.get("sha256") != _sha256(week_directory / filename):
            raise ValueError(f"{week_directory.name}: {filename} hash mismatch")

    sessions = parquet.read_table(
        week_directory / "sessions.parquet", columns=list(SESSION_COLUMNS)
    ).to_pylist()
    user_by_session = {row["session_id"]: row["user_id"] for row in sessions}
    workflow_by_session = root_workflow_map(sessions)

    base_columns = [column for column in REQUEST_COLUMNS if column != "block_ids"]
    base_rows = parquet.read_table(requests_path, columns=base_columns).to_pylist()
    eligible = []
    for row_index, row in enumerate(base_rows):
        role_tokens = row["role_tokens"] or {}
        prompt_tokens = sum(value or 0 for value in role_tokens.values())
        if (
            prompt_tokens <= max_prompt_tokens
            and row["start_ms"] is not None
            and row["end_ms"] is not None
            and row["session_id"] in user_by_session
        ):
            eligible.append((row_index, row, prompt_tokens))

    if not eligible:
        raise ValueError(f"{week_directory.name}: no requests fit the context filter")

    selected_base = {}
    for row_index, row, prompt_tokens in eligible:
        selected_base[row_index] = {
            "session_id": row["session_id"],
            "workflow": workflow_by_session[row["session_id"]],
            # Account/model/provider IDs scope lookup and are never emitted.
            "cache_namespace": (
                user_by_session[row["session_id"]],
                row["model"] or "unknown",
                row["provider"] or "unknown",
            ),
            "step": int(row["step"]),
            "start_ms": int(row["start_ms"]),
            "end_ms": int(row["end_ms"]),
            "trigger": row["step_trigger"] or "unknown",
            "prompt_tokens": prompt_tokens,
        }

    selected = []
    row_index = 0
    for batch in parquet.ParquetFile(requests_path).iter_batches(
        columns=["block_ids"], batch_size=128
    ):
        for block_row in batch.to_pylist():
            base = selected_base.get(row_index)
            if base is not None:
                block_ids = block_row["block_ids"]
                if block_ids is None:
                    raise ValueError("selected request lacks block IDs")
                selected.append(base | {"blocks": tuple(int(block) for block in block_ids)})
            row_index += 1
    if row_index != len(base_rows):
        raise ValueError("request row order changed between projected table reads")
    selected.sort(key=lambda row: (row["start_ms"], row["end_ms"], row["session_id"], row["step"]))
    session_steps: dict[str, list[dict]] = defaultdict(list)
    for row in selected:
        session_steps[row["session_id"]].append(row)
    for rows in session_steps.values():
        rows.sort(key=lambda row: row["step"])
        for previous, current in zip(rows, rows[1:]):
            if current["step"] == previous["step"] + 1:
                current["shared_prefix_candidate_blocks"] = common_prefix_blocks(
                    previous["blocks"], current["blocks"]
                )
    for row in selected:
        row.setdefault("shared_prefix_candidate_blocks", 0)
    scope = {
        "all_requests": len(base_rows),
        "requests_under_context_limit": len(eligible),
        "selected_requests": len(selected),
        "selected_fraction_of_eligible": len(selected) / len(eligible),
        "model_provider_pairs_in_selected_scope": len(
            {
                row["cache_namespace"][1:]
                for row in selected
            }
        ),
        "max_prompt_tokens": max_prompt_tokens,
        "model_and_provider_labels_emitted": False,
        "account_scoped_cache_namespace": True,
        "eligible_source_sha256": _sha256(requests_path),
        "dataset_revision": source_revision,
    }
    return scope, selected


def replay_flat_block_lru(
    requests: list[dict], capacity_blocks: int, *, replacement: str = "lru"
) -> dict:
    """Replay starts/completions with a flat block-key LRU/LFU and prefix pinning.

    At request start, the longest resident leading block prefix is touched and
    pinned. At completion, pins are released and all observed prompt blocks are
    inserted. Equal-time completions are processed before starts. In-flight
    requests pin only the prefix found at start; newly computed blocks are not
    modeled as pinned.
    """
    if capacity_blocks <= 0:
        raise ValueError("capacity_blocks must be positive")
    if replacement not in {"lru", "lfu"}:
        raise ValueError("replacement must be 'lru' or 'lfu'")

    cache: OrderedDict[tuple, None] = OrderedDict()
    pin_counts: dict[tuple, int] = defaultdict(int)
    frequencies: dict[tuple, int] = defaultdict(int)
    last_touch: dict[tuple, int] = {}
    active: dict[int, tuple[list[tuple], dict]] = {}
    request_by_session: dict[str, list[dict]] = defaultdict(list)
    for request in requests:
        request_by_session[request["session_id"]].append(request)
    for session_rows in request_by_session.values():
        session_rows.sort(key=lambda row: row["step"])
        previous = None
        for request in session_rows:
            if "shared_prefix_candidate_blocks" not in request:
                request["shared_prefix_candidate_blocks"] = (
                    common_prefix_blocks(previous["blocks"], request["blocks"])
                    if previous is not None and request["step"] == previous["step"] + 1
                    else 0
                )
            previous = request
    events = []
    for index, request in enumerate(requests):
        if request["end_ms"] < request["start_ms"]:
            raise ValueError("request end precedes start")
        events.append((request["start_ms"], 1, index, request))
        events.append((request["end_ms"], 0, index, request))

    counters: dict[str, dict] = defaultdict(
        lambda: {
            "requests": 0,
            "prompt_blocks": 0,
            "modeled_prefix_hit_blocks": 0,
            "shared_prefix_candidate_blocks": 0,
            "modeled_shared_prefix_hit_blocks": 0,
            "shared_prefix_miss_blocks": 0,
            "prefix_hit_requests": 0,
            "evicted_blocks": 0,
            "insertions_blocked_by_pins": 0,
        }
    )
    workflow_counters: dict[tuple[str, str], dict] = defaultdict(
        lambda: {
            "requests": 0,
            "tool_candidate_blocks": 0,
            "tool_hit_blocks": 0,
            "tool_miss_blocks": 0,
        }
    )
    logical_clock = 0
    for _timestamp, event_kind, index, request in sorted(events, key=lambda item: item[:3]):
        logical_clock += 1
        stats = counters[request["trigger"]]
        workflow_stats = workflow_counters[(request["workflow"], request["trigger"])]
        key_prefix = request["cache_namespace"]
        if event_kind == 1:
            if index in active:
                raise ValueError("duplicate request start event")
            stats["requests"] += 1
            stats["prompt_blocks"] += len(request["blocks"])
            workflow_stats["requests"] += 1
            common = request["shared_prefix_candidate_blocks"]
            stats["shared_prefix_candidate_blocks"] += common
            if request["trigger"] == "tool":
                workflow_stats["tool_candidate_blocks"] += common

            matched_keys = []
            for block in request["blocks"]:
                cache_key = (*key_prefix, block)
                if cache_key not in cache:
                    break
                cache.move_to_end(cache_key)
                last_touch[cache_key] = logical_clock
                frequencies[cache_key] += 1
                pin_counts[cache_key] += 1
                matched_keys.append(cache_key)
            hit_count = len(matched_keys)
            stats["modeled_prefix_hit_blocks"] += hit_count
            stats["modeled_shared_prefix_hit_blocks"] += min(common, hit_count)
            stats["shared_prefix_miss_blocks"] += max(0, common - hit_count)
            if request["trigger"] == "tool":
                workflow_stats["tool_hit_blocks"] += min(common, hit_count)
                workflow_stats["tool_miss_blocks"] += max(0, common - hit_count)
            if hit_count:
                stats["prefix_hit_requests"] += 1
            active[index] = (matched_keys, request)
            continue

        matched = active.pop(index, None)
        if matched is None:
            raise ValueError("completion without matching request start")
        matched_keys, _ = matched
        for cache_key in matched_keys:
            pin_counts[cache_key] -= 1
            if pin_counts[cache_key] == 0:
                del pin_counts[cache_key]

        for block in request["blocks"]:
            cache_key = (*key_prefix, block)
            if cache_key in cache:
                cache.move_to_end(cache_key)
                last_touch[cache_key] = logical_clock
                continue
            while len(cache) >= capacity_blocks:
                victim = next(
                    (candidate for candidate in cache if pin_counts.get(candidate, 0) == 0),
                    None,
                )
                if victim is None:
                    stats["insertions_blocked_by_pins"] += 1
                    break
                if replacement == "lfu":
                    eligible = [
                        candidate
                        for candidate in cache
                        if pin_counts.get(candidate, 0) == 0
                    ]
                    victim = min(
                        eligible,
                        key=lambda candidate: (
                            frequencies[candidate],
                            last_touch[candidate],
                        ),
                    )
                else:
                    eligible = [
                        candidate
                        for candidate in cache
                        if pin_counts.get(candidate, 0) == 0
                    ]
                    victim = min(eligible, key=lambda candidate: last_touch[candidate])
                del cache[victim]
                stats["evicted_blocks"] += 1
            else:
                cache[cache_key] = None
                last_touch[cache_key] = logical_clock
                frequencies[cache_key] = 0
                continue
            if len(cache) < capacity_blocks:
                cache[cache_key] = None
                last_touch[cache_key] = logical_clock
                frequencies[cache_key] = 0

    if active:
        raise ValueError("replay ended with active requests")

    by_trigger = {}
    for trigger, stats in sorted(counters.items()):
        candidate = stats["shared_prefix_candidate_blocks"]
        by_trigger[trigger] = {
            **stats,
            "modeled_prefix_hit_fraction": (
                stats["modeled_prefix_hit_blocks"] / stats["prompt_blocks"]
                if stats["prompt_blocks"]
                else None
            ),
            "modeled_shared_prefix_hit_fraction": (
                stats["modeled_shared_prefix_hit_blocks"] / candidate if candidate else None
            ),
            "shared_prefix_miss_fraction": (
                stats["shared_prefix_miss_blocks"] / candidate if candidate else None
            ),
        }
    return {
        "capacity_blocks": capacity_blocks,
        "capacity_tokens": capacity_blocks * BLOCK_TOKENS,
        "replacement": f"flat-block-{replacement}",
        "event_order": "completion_before_start_at_equal_timestamp",
        "pin_model": "resident leading-prefix blocks pinned from observed start_ms to end_ms",
        "insert_model": "all prompt blocks inserted at observed end_ms",
        "inflight_new_blocks_pinned": False,
        "cache_entries_at_end": len(cache),
        "by_next_request_trigger": by_trigger,
        "tool_workflow_distribution": {
            "workflow_clusters": sum(
                trigger == "tool" for _, trigger in workflow_counters
            ),
            "workflow_clusters_with_candidate_shared_prefix": sum(
                values["tool_candidate_blocks"] > 0
                for (_, trigger), values in workflow_counters.items()
                if trigger == "tool"
            ),
            "workflow_clusters_with_modeled_shared_prefix_miss": sum(
                values["tool_miss_blocks"] > 0
                for (_, trigger), values in workflow_counters.items()
                if trigger == "tool"
            ),
            "shared_prefix_candidate_blocks": sum(
                values["tool_candidate_blocks"]
                for (_, trigger), values in workflow_counters.items()
                if trigger == "tool"
            ),
            "modeled_shared_prefix_hit_blocks": sum(
                values["tool_hit_blocks"]
                for (_, trigger), values in workflow_counters.items()
                if trigger == "tool"
            ),
            "modeled_shared_prefix_miss_blocks": sum(
                values["tool_miss_blocks"]
                for (_, trigger), values in workflow_counters.items()
                if trigger == "tool"
            ),
        },
    }


def run_week(week_directory: Path, *, source_revision: str, capacities_tokens: list[int],
             max_prompt_tokens: int) -> dict:
    manifest_path = week_directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("block_tokens") != BLOCK_TOKENS:
        raise ValueError("dataset block size is not 16 tokens")
    scope, requests = load_scoped_requests(
        week_directory,
        source_revision=source_revision,
        max_prompt_tokens=max_prompt_tokens,
    )
    capacities_blocks = []
    for capacity_tokens in capacities_tokens:
        if capacity_tokens <= 0 or capacity_tokens % BLOCK_TOKENS:
            raise ValueError("capacities must be positive multiples of the block size")
        capacities_blocks.append(capacity_tokens // BLOCK_TOKENS)
    capacity_sweep = [
        replay_flat_block_lru(requests, capacity, replacement=replacement)
        for replacement in ("lru", "lfu")
        for capacity in capacities_blocks
    ]
    sweep_by_policy_and_capacity = {
        (row["replacement"].removeprefix("flat-block-"), row["capacity_tokens"]): row
        for row in capacity_sweep
    }
    return {
        "week": manifest["week"],
        "source": {
            "dataset_revision": source_revision,
            "manifest_sha256": _sha256(manifest_path),
            "requests_sha256": _sha256(week_directory / "requests.parquet"),
        },
        "scope": scope,
        "model_only_replay": True,
        "capacity_sweep": capacity_sweep,
        "policy_sensitivity": {
            "interpretation": "modeled block-hit differences only; not latency, cost, or deployment gain",
            "by_capacity_tokens": {
                str(capacity_tokens): {
                    "tool_modeled_hit_blocks_lfu_minus_lru": (
                        sweep_by_policy_and_capacity[("lfu", capacity_tokens)][
                            "by_next_request_trigger"
                        ].get("tool", {}).get("modeled_shared_prefix_hit_blocks", 0)
                        - sweep_by_policy_and_capacity[("lru", capacity_tokens)][
                            "by_next_request_trigger"
                        ].get("tool", {}).get("modeled_shared_prefix_hit_blocks", 0)
                    ),
                    "tool_hit_request_opportunities_lfu_minus_lru": (
                        sweep_by_policy_and_capacity[("lfu", capacity_tokens)][
                            "by_next_request_trigger"
                        ].get("tool", {}).get("prefix_hit_requests", 0)
                        - sweep_by_policy_and_capacity[("lru", capacity_tokens)][
                            "by_next_request_trigger"
                        ].get("tool", {}).get("prefix_hit_requests", 0)
                    ),
                }
                for capacity_tokens in capacities_tokens
            },
        },
        "inferential_limits": {
            "sglang_cache_policy_reproduced": False,
            "actual_cache_hits_or_evictions_observed": False,
            "latency_or_profit_inferred": False,
            "reason": (
                "This flat-block LRU abstracts block-level request starts/completions. "
                "SGLang 0.5.3.post1 uses radix-tree leaf eviction and runtime lock references; "
                "the public trace has no scheduler admission timestamps or lock-state events."
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--week", action="append", required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--capacity-tokens", type=int, action="append", default=None)
    parser.add_argument("--max-prompt-tokens", type=int, default=4096)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    capacities = args.capacity_tokens or [4096, 8192, 16384]
    results = [
        run_week(
            args.release_dir / week,
            source_revision=args.source_revision,
            capacities_tokens=capacities,
            max_prompt_tokens=args.max_prompt_tokens,
        )
        for week in args.week
    ]
    payload = {
        "schema_version": "routeinfra.freeinference-flat-block-replacement-replay.v1",
        "model": "flat-block-lru-and-lfu-sensitivity-model",
        "weeks": results,
        "privacy": {
            "raw_prompts_emitted": False,
            "block_ids_emitted": False,
            "session_or_account_ids_emitted": False,
            "model_and_provider_labels_emitted": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"Wrote model-only block-replacement replay for {len(results)} weeks; "
        "counts are not live SGLang cache evidence or latency/profit estimates."
    )


if __name__ == "__main__":
    main()
