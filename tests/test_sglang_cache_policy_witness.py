import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from validate_sglang_cache_policy_witness import (  # noqa: E402
    ORDER,
    PROMPT_TOKENS,
    summarize,
)


def rows(*, a_probe_cached, b_probe_cached):
    return {
        name: {
            "cached_tokens": (
                PROMPT_TOKENS - 16
                if name == "A_touch"
                else a_probe_cached
                if name == "A_probe"
                else b_probe_cached
                if name == "B_probe"
                else 0
            ),
            "output_sha256": "same-output",
        }
        for name in ORDER
    }


def test_policy_summary_does_not_call_probe_misses_eviction_counters():
    result = summarize(
        {
            "lru": rows(a_probe_cached=0, b_probe_cached=0),
            "lfu": rows(a_probe_cached=0, b_probe_cached=0),
        }
    )
    assert result["warm_hit_witness_passed"]
    assert not result["lru_lfu_post_pressure_outcome_differs"]
    assert not result["internal_radix_eviction_count_observed"]


def test_policy_summary_detects_only_observed_post_pressure_difference():
    result = summarize(
        {
            "lru": rows(a_probe_cached=0, b_probe_cached=0),
            "lfu": rows(a_probe_cached=208, b_probe_cached=0),
        }
    )
    assert result["lru_lfu_post_pressure_outcome_differs"]


def test_policy_summary_rejects_missing_warm_hit_witness():
    lru = rows(a_probe_cached=0, b_probe_cached=0)
    lru["A_touch"]["cached_tokens"] = 0
    try:
        summarize(
            {
                "lru": lru,
                "lfu": rows(a_probe_cached=0, b_probe_cached=0),
            }
        )
    except ValueError as exc:
        assert "repeated-prefix cache-hit witness failed" in str(exc)
    else:
        raise AssertionError("missing warm-hit evidence must fail closed")
