import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from replay_freeinference_flat_lru import replay_flat_block_lru  # noqa: E402


def request(session, step, start, end, blocks, *, trigger="tool", namespace=("u", "m", "p")):
    return {
        "session_id": session,
        "workflow": session,
        "cache_namespace": namespace,
        "step": step,
        "start_ms": start,
        "end_ms": end,
        "trigger": trigger,
        "prompt_tokens": 16 * len(blocks),
        "blocks": tuple(blocks),
    }


def test_flat_lru_counts_shared_prefix_hits_and_capacity_misses():
    rows = [
        request("s", 0, 0, 1, [1, 2]),
        request("s", 1, 2, 3, [1, 2, 3]),
    ]

    ample = replay_flat_block_lru(rows, capacity_blocks=3)["by_next_request_trigger"]["tool"]
    assert ample["shared_prefix_candidate_blocks"] == 2
    assert ample["modeled_shared_prefix_hit_blocks"] == 2
    assert ample["shared_prefix_miss_blocks"] == 0

    constrained = replay_flat_block_lru(rows, capacity_blocks=1)["by_next_request_trigger"]["tool"]
    assert constrained["modeled_shared_prefix_hit_blocks"] == 0
    assert constrained["shared_prefix_miss_blocks"] == 2


def test_inflight_prefix_pin_blocks_eviction_until_request_completion():
    rows = [
        request("prime", 0, 0, 1, [1]),
        request("active", 0, 2, 6, [1]),
        request("pressure", 0, 3, 4, [2]),
        request("resume", 1, 7, 8, [1]),
    ]

    result = replay_flat_block_lru(rows, capacity_blocks=1)
    totals = result["by_next_request_trigger"]
    assert totals["tool"]["insertions_blocked_by_pins"] == 1
    assert totals["tool"]["modeled_prefix_hit_blocks"] == 2


def test_equal_time_completion_precedes_start_and_cache_namespaces_are_isolated():
    rows = [
        request("a", 0, 0, 1, [7]),
        request("b", 0, 1, 2, [7], namespace=("other-user", "m", "p")),
    ]

    result = replay_flat_block_lru(rows, capacity_blocks=2)
    totals = result["by_next_request_trigger"]["tool"]
    assert totals["modeled_prefix_hit_blocks"] == 0
    assert result["event_order"] == "completion_before_start_at_equal_timestamp"


def test_flat_lfu_prefers_a_repeatedly_accessed_prefix_over_lru_recency():
    rows = [
        request("a", 0, 0, 1, [1]),
        request("b", 0, 2, 3, [2]),
        request("a", 1, 4, 5, [1]),
        request("a", 2, 6, 7, [1]),
        request("b", 1, 8, 9, [2]),
        request("c", 0, 10, 11, [3]),
        request("a", 3, 12, 13, [1]),
    ]

    lru = replay_flat_block_lru(rows, capacity_blocks=2, replacement="lru")
    lfu = replay_flat_block_lru(rows, capacity_blocks=2, replacement="lfu")
    assert (
        lfu["by_next_request_trigger"]["tool"]["modeled_prefix_hit_blocks"]
        > lru["by_next_request_trigger"]["tool"]["modeled_prefix_hit_blocks"]
    )
    assert lfu["replacement"] == "flat-block-lfu"
