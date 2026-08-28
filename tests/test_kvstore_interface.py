"""Tests for KVStore adapter interface."""

from routeinfra.fusion_infer.kv_controller.base import (
    AsyncHandle,
    BlockSpec,
    MatchPlan,
    WaitPolicy,
    WaitResult,
)


def test_match_plan():
    blocks = [BlockSpec(block_id="b0", valid_len=16, start_token_idx=0, end_token_idx=16)]
    plan = MatchPlan(matched_len=16, blocks=blocks, tier="gpu")
    assert plan.matched_len == 16
    assert len(plan.blocks) == 1
    assert plan.blocks[0].block_id == "b0"


def test_async_handle():
    h = AsyncHandle(id="prefetch_1", deadline_ts=0.0, status="pending")
    assert h.id == "prefetch_1"
    assert h.status == "pending"


def test_wait_result():
    r = WaitResult(ready=True, effective_len=32)
    assert r.ready
    assert r.effective_len == 32


def test_wait_policy():
    assert WaitPolicy.BEST_EFFORT == "best_effort"
    assert WaitPolicy.TIMEOUT == "timeout"
    assert WaitPolicy.WAIT_COMPLETE == "wait_complete"
