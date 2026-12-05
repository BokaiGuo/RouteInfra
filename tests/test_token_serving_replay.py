import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
import time

import pytest

from routeinfra.research.serving_forks import Fork, Parent
from routeinfra.research.token_serving_replay import (
    Branch, CliffGate, TokenReply, TokenStage, Window, assess_cliff, replay_tokens,
    run_cliff_block, semantic_view,
)


def test_exact_token_failure_blocks_descendants_and_does_not_expose_answers():
    trace = (TokenStage("start", input_ids=(1,), output_ids=(3,)),
             TokenStage("tool", ("start",), tool_wait_s=.001,
                        tool_kind="lookup", declared_result_size="short"),
             TokenStage("resume", ("tool",), input_ids=(1, 3, 9), output_ids=(4,)),
             TokenStage("next", ("resume",), input_ids=(8,), output_ids=(7,)))
    seen = []

    async def generate(ids, limit):
        seen.append((ids, limit))
        return TokenReply(time.monotonic(), (3,), len(ids))

    a, tool, resumed, blocked = asyncio.run(replay_tokens(trace, generate))
    assert a.error is None and tool.dispatched >= a.finished and resumed.dispatched >= tool.finished
    assert resumed.error == "TokenMismatch" and blocked.error == "dependency_failed"
    assert seen == [((1,), 1), ((1, 3, 9), 1)]
    assert semantic_view(trace, visible=False) == []
    assert semantic_view(trace, visible=True)[1]["declared_result_size"] == "short"
    assert all("output_ids" not in x for x in semantic_view(trace, visible=True))


GATE = CliffGate(2, 4, .2, 1, .05)
QUIET = Window(20, 20, 0, 1, 20, True)
SLOW = Window(20, 14, 0, 9, 20, True)


def branch(window):
    return Branch("t0", "same", (window, window))


def test_cliff_gate_rejects_ordinary_drain_and_unmatched_arrivals():
    branches = {("quiet", "hold"): branch(QUIET), ("burst", "hold"): branch(SLOW),
                ("burst", "drain"): branch(SLOW), ("burst", "admission"): branch(QUIET)}
    assert assess_cliff(branches, GATE)["cliff_candidate"]
    branches["burst", "drain"] = branch(QUIET)
    assert not assess_cliff(branches, GATE)["persistent"]
    branches["burst", "drain"] = branch(replace(SLOW, burst_pending=1))
    assert not assess_cliff(branches, GATE)["persistent"]
    branches["burst", "drain"] = branch(replace(SLOW, offered=19))
    assert not assess_cliff(branches, GATE)["comparable"]


def test_counterbalanced_fork_order_and_reuse_is_rejected():
    parent = Parent("config", "trace", "warm", "observed")
    seen = []

    @asynccontextmanager
    async def factory(p):
        yield Fork(str(len(seen)), p, None)

    async def collect(f, history, arm):
        seen.append((history, arm))
        return branch(QUIET if history == "quiet" or arm == "admission" else SLOW)

    _, verdict = asyncio.run(run_cliff_block(factory, parent, collect, GATE, reverse=True))
    assert verdict["cliff_candidate"] and seen[0] == ("burst", "admission")

    @asynccontextmanager
    async def reused(p):
        yield Fork("duplicate", p, None)

    with pytest.raises(ValueError, match="fork reuse"):
        asyncio.run(run_cliff_block(reused, parent, collect, GATE))
