# SPDX-License-Identifier: Apache-2.0
"""Token-attested DAG replay and a reconstructed-parent serving cliff assay."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import json
import math
import time
from typing import Literal
from urllib.request import Request, urlopen

from .serving_forks import Event, Fork, ForkFactory, Parent, Reply, Stage, digest, replay

Tokens = tuple[int, ...]
History = Literal["quiet", "burst"]
Arm = Literal["hold", "drain", "admission"]


def token_digest(tokens: Tokens) -> str:
    return digest(json.dumps(tokens, separators=(",", ":")))


def _tokens(ids: Tokens) -> bool:
    return isinstance(ids, tuple) and bool(ids) and all(type(i) is int and i >= 0 for i in ids)


@dataclass(frozen=True)
class TokenStage:
    key: str
    parents: tuple[str, ...] = ()
    arrival_s: float = 0
    tool_wait_s: float = 0
    input_ids: Tokens = ()
    output_ids: Tokens = ()
    tool_kind: str | None = None
    declared_result_size: str | None = None

    def __post_init__(self):
        if self.tool_kind is None:
            if not (_tokens(self.input_ids) and _tokens(self.output_ids)) or self.tool_wait_s:
                raise ValueError("model stage requires recorded input/output IDs")
            if self.declared_result_size is not None:
                raise ValueError("tool metadata on model stage")
        elif not self.tool_kind or self.input_ids or self.output_ids:
            raise ValueError("tool stage cannot generate model tokens")


@dataclass(frozen=True)
class TokenReply:
    first_token: float
    output_ids: Tokens
    prompt_tokens: int


class TokenMismatch(ValueError):
    """Observed engine output differs from the frozen token sequence."""


class SGLangTokenEndpoint:
    """Native /generate adapter for streaming delta output IDs."""

    def __init__(self, base_url: str, timeout_s: float = 30):
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("invalid timeout")
        self.url = base_url.rstrip("/") + "/generate"
        self.timeout_s = timeout_s

    async def generate(self, ids: Tokens, limit: int) -> TokenReply:
        if not _tokens(ids) or type(limit) is not int or limit < 1:
            raise ValueError("invalid token request")

        def fetch():
            body = dict(input_ids=ids, stream=True, sampling_params={
                "max_new_tokens": limit, "temperature": 0, "ignore_eos": True})
            req = Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
            first, metadata = None, {}
            tokens = []
            done = False
            with urlopen(req, timeout=self.timeout_s) as response:
                for raw in response:
                    if not raw.startswith(b"data:"):
                        continue
                    payload = raw[5:].strip()
                    if payload == b"[DONE]":
                        done = True
                        break
                    row = json.loads(payload)
                    if "error" in row:
                        raise ValueError("generation failed")
                    metadata = row["meta_info"]
                    delta = row["output_ids"]
                    if not isinstance(delta, list) or any(type(x) is not int or x < 0 for x in delta):
                        raise ValueError("invalid token delta")
                    count = metadata["completion_tokens"]
                    if type(count) is not int or not len(tokens) <= count <= limit:
                        raise ValueError("invalid stream token count")
                    expected = count - len(tokens)
                    # Some native streams include detokenizer readback context
                    # on the first generated chunk; accept only an exact suffix.
                    if first is None and expected and len(delta) > expected:
                        echo = tuple(delta[:-expected])
                        if len(echo) > len(ids) or echo != ids[-len(echo):]:
                            raise ValueError("invalid prompt echo")
                        delta = delta[-expected:]
                    if len(delta) != expected:
                        raise ValueError("invalid stream token count")
                    if delta:
                        first = time.monotonic() if first is None else first
                        tokens.extend(delta)
            if not done or first is None or len(tokens) != limit or metadata["prompt_tokens"] != len(ids):
                raise ValueError("incomplete token stream")
            return TokenReply(first, tuple(tokens), metadata["prompt_tokens"])

        return await asyncio.to_thread(fetch)


async def replay_tokens(
    trace: tuple[TokenStage, ...],
    generate: Callable[[Tokens, int], Awaitable[TokenReply]],
) -> tuple[Event, ...]:
    """Free-generate and check every token; never pass answers to the backend."""
    by_key = {s.key: s for s in trace}
    if len(by_key) != len(trace):
        raise ValueError("duplicate stage key")

    async def send(key: str) -> Reply:
        stage = by_key[key]
        before = time.monotonic()
        result = await generate(stage.input_ids, len(stage.output_ids))
        if (not _tokens(result.output_ids) or result.output_ids != stage.output_ids
                or type(result.prompt_tokens) is not int or result.prompt_tokens != len(stage.input_ids)):
            raise TokenMismatch("engine token identity mismatch")
        if not before <= result.first_token <= time.monotonic():
            raise ValueError("first-token timestamp outside request")
        return Reply(result.first_token, result.prompt_tokens, len(result.output_ids),
                     token_digest(result.output_ids))

    return await replay(tuple(Stage(s.key, s.parents, s.arrival_s, s.tool_wait_s,
                                    s.key if s.input_ids else None)
                              for s in trace), send)


def semantic_view(trace: tuple[TokenStage, ...], *, visible: bool) -> list[dict]:
    """Only pre-declared DAG/tool metadata; no recorded outputs or true history label."""
    return [
        {"key": s.key, "parents": list(s.parents), "tool": s.tool_kind,
         "declared_result_size": s.declared_result_size}
        for s in trace
    ] if visible else []


@dataclass(frozen=True)
class Window:
    """Equal-duration post-frontier window; counts are not cumulative."""

    offered: int
    completed: int
    burst_pending: int
    prefix_misses: int
    prefix_lookups: int
    all_tokens_valid: bool

    def __post_init__(self):
        counts = (self.offered, self.completed, self.burst_pending, self.prefix_misses, self.prefix_lookups)
        if any(type(x) is not int or x < 0 for x in counts) or self.prefix_misses > self.prefix_lookups:
            raise ValueError("invalid window counters")


@dataclass(frozen=True)
class Branch:
    """The adapter returns counters only after intervention has been withdrawn."""

    frontier: str
    common_trace: str
    windows: tuple[Window, ...]
    intervention_cost: float = 0


@dataclass(frozen=True)
class CliffGate:
    final_windows: int
    min_completion_deficit: int
    min_miss_rate_gap: float
    recovery_completion_tolerance: int
    recovery_miss_rate_tolerance: float

    def __post_init__(self):
        if (self.final_windows < 2 or self.min_completion_deficit <= 0
                or self.recovery_completion_tolerance < 0
                or not 0 < self.min_miss_rate_gap <= 1
                or not 0 <= self.recovery_miss_rate_tolerance < self.min_miss_rate_gap
                or self.recovery_completion_tolerance >= self.min_completion_deficit):
            raise ValueError("invalid persistence/recovery bands")


def assess_cliff(branches: dict[tuple[History, Arm], Branch], gate: CliffGate) -> dict[str, bool]:
    quiet, hold, drain, admission = (branches[k] for k in
        (("quiet", "hold"), ("burst", "hold"), ("burst", "drain"), ("burst", "admission")))
    n = len(quiet.windows)
    comparable = (n >= gate.final_windows
                  and all(b.frontier and b.frontier == quiet.frontier
                          and b.common_trace and b.common_trace == quiet.common_trace
                          and len(b.windows) == n
                          and math.isfinite(b.intervention_cost) and b.intervention_cost >= 0
                          and [w.offered for w in b.windows] == [w.offered for w in quiet.windows]
                          and all(w.all_tokens_valid for w in b.windows) for b in branches.values()))
    if not comparable:
        return {"comparable": False, "persistent": False, "recovered": False, "cliff_candidate": False}

    def compare(branch, *, recovery):
        for q, b in zip(quiet.windows[-gate.final_windows:], branch.windows[-gate.final_windows:], strict=True):
            if q.burst_pending or b.burst_pending or not q.prefix_lookups or not b.prefix_lookups:
                return False
            deficit = q.completed - b.completed
            gap = b.prefix_misses / b.prefix_lookups - q.prefix_misses / q.prefix_lookups
            if recovery:
                if abs(deficit) > gate.recovery_completion_tolerance or abs(gap) > gate.recovery_miss_rate_tolerance:
                    return False
            elif deficit < gate.min_completion_deficit or gap < gate.min_miss_rate_gap:
                return False
        return True

    persistent = compare(hold, recovery=False) and compare(drain, recovery=False)
    recovered = compare(admission, recovery=True)
    return {"comparable": True, "persistent": persistent, "recovered": recovered,
            "cliff_candidate": persistent and recovered}


async def run_cliff_block(
    factory: ForkFactory, parent: Parent,
    collect: Callable[[Fork, History, Arm], Awaitable[Branch]],
    gate: CliffGate, *, reverse: bool = False,
) -> tuple[dict[tuple[History, Arm], Branch], dict[str, bool]]:
    """Fork before the history diverges; collect on fresh, attested instances."""
    menu: tuple[tuple[History, Arm], ...] = (
        ("quiet", "hold"), ("burst", "hold"), ("burst", "drain"), ("burst", "admission"),
    )
    branches = {}
    seen = set()
    for history, arm in menu[::-1] if reverse else menu:
        async with factory(parent) as fork:
            if not fork.instance_id or fork.instance_id in seen or fork.observed_parent != parent:
                raise ValueError("parent mismatch or fork reuse")
            seen.add(fork.instance_id)
            branches[history, arm] = await collect(fork, history, arm)
    return branches, assess_cliff(branches, gate)
