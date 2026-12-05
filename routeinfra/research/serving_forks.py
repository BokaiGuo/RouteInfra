# SPDX-License-Identifier: Apache-2.0
"""Research-only same-parent serving replay and paid information accounting."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
import urllib.request
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from typing import Awaitable, Callable, Protocol


def digest(data: str) -> str:
    return hashlib.sha256(data.encode()).hexdigest()


@dataclass(frozen=True)
class Stage:
    key: str
    parents: tuple[str, ...] = ()
    offset_s: float = 0
    tool_wait_s: float = 0
    request_json: str | None = None
    expected_tokens: int | None = None


@dataclass(frozen=True)
class Event:
    key: str
    eligible: float
    dispatched: float
    finished: float
    first_chunk: float | None
    error: str | None = None


@dataclass(frozen=True)
class Reply:
    first_chunk: float
    prompt_tokens: int
    completion_tokens: int
    content_digest: str


class ChatEndpoint:
    """Shared OpenAI-compatible streaming transport; chunk time is not token ITL."""

    def __init__(self, base_url: str, timeout_s: float = 30):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    async def stream(self, payload: str) -> Reply:
        def request() -> Reply:
            body = json.loads(payload)
            body.update(stream=True, stream_options={"include_usage": True})
            req = urllib.request.Request(
                self.base_url + "/v1/chat/completions", json.dumps(body).encode(),
                {"Content-Type": "application/json"},
            )
            first = usage = None
            content = []
            finished = done = False
            with urllib.request.urlopen(req, timeout=self.timeout_s) as response:
                for raw in response:
                    if not raw.startswith(b"data:"):
                        continue
                    line = raw[5:].strip()
                    if line == b"[DONE]":
                        done = True
                        break
                    obj = json.loads(line)
                    if "error" in obj:
                        raise ValueError("engine returned a stream error")
                    usage = obj.get("usage") or usage
                    for choice in obj.get("choices", ()):
                        delta = choice.get("delta", {})
                        value = delta.get("content")
                        tools = delta.get("tool_calls")
                        if value or tools:
                            if first is None:
                                first = time.monotonic()
                            content.append(value or json.dumps(tools, sort_keys=True))
                        finished |= choice.get("finish_reason") is not None
            if not (done and finished and usage and first is not None):
                raise ValueError("incomplete streaming response")
            prompt, completion = usage["prompt_tokens"], usage["completion_tokens"]
            if type(prompt) is not int or type(completion) is not int or min(prompt, completion) < 1:
                raise ValueError("invalid token usage")
            limit = body.get("max_completion_tokens", body.get("max_tokens"))
            if type(limit) is not int or not 1 <= completion <= limit:
                raise ValueError("missing or violated output cap")
            return Reply(first, prompt, completion, digest("".join(content)))
        return await asyncio.to_thread(request)

    async def scrape(self) -> str:
        def fetch() -> str:
            with urllib.request.urlopen(self.base_url + "/metrics", timeout=self.timeout_s) as response:
                return response.read().decode()
        return await asyncio.to_thread(fetch)


async def replay(stages: tuple[Stage, ...], send: Callable[[str], Awaitable[Reply]]) -> tuple[Event, ...]:
    """Run an immutable, topologically ordered recorded-input DAG."""
    if not stages:
        raise ValueError("empty DAG")
    seen = set()
    for stage in stages:
        if (not stage.key or stage.key in seen or not set(stage.parents) <= seen
                or any(not math.isfinite(x) or x < 0 for x in (stage.offset_s, stage.tool_wait_s))
                or (stage.request_json is not None and stage.tool_wait_s)):
            raise ValueError("invalid DAG stage or non-topological ordering")
        seen.add(stage.key)
    start = time.monotonic()
    pending: dict[str, asyncio.Task[Event]] = {}

    async def run(stage: Stage) -> Event:
        parents = await asyncio.gather(*(pending[p] for p in stage.parents))
        due = max(start + stage.offset_s, *(p.finished for p in parents)) if parents else start + stage.offset_s
        await asyncio.sleep(max(0, due - time.monotonic()))
        sent = time.monotonic()
        if any(p.error for p in parents):
            return Event(stage.key, due, sent, sent, None, "dependency_failed")
        try:
            if stage.request_json is None:
                await asyncio.sleep(stage.tool_wait_s)
                first = None
            else:
                response = await send(stage.request_json)
                if stage.expected_tokens is not None and response.prompt_tokens != stage.expected_tokens:
                    raise ValueError("prompt token count mismatch")
                first = response.first_chunk
            return Event(stage.key, due, sent, time.monotonic(), first)
        except (ValueError, OSError, KeyError, TimeoutError) as exc:
            return Event(stage.key, due, sent, time.monotonic(), None, type(exc).__name__)

    for stage in stages:
        pending[stage.key] = asyncio.create_task(run(stage))
    try:
        return tuple(await asyncio.gather(*pending.values()))
    finally:
        for task in pending.values():
            task.cancel()
        await asyncio.gather(*pending.values(), return_exceptions=True)


@dataclass(frozen=True)
class Parent:
    config_digest: str
    workload_digest: str
    warmup_digest: str
    observed_state_digest: str


@dataclass(frozen=True)
class Fork:
    instance_id: str
    observed_parent: Parent
    endpoint: ChatEndpoint


class ForkFactory(Protocol):
    def __call__(self, parent: Parent) -> AbstractAsyncContextManager[Fork]: ...


def process_factory(
    command: tuple[str, ...], base_url: str,
    reconstruct: Callable[[ChatEndpoint], Awaitable[Parent]],
    *, startup_cap_s: float = 30,
) -> ForkFactory:
    """Use a dedicated local port and operator-pinned engine command (no shell).

    `reconstruct` must replay warmup and independently attest observed state;
    it must not echo the desired Parent. No raw KV snapshot is assumed.
    """
    if not command or not math.isfinite(startup_cap_s) or startup_cap_s <= 0:
        raise ValueError("invalid engine startup configuration")

    @asynccontextmanager
    async def launch(_parent: Parent):
        endpoint = ChatEndpoint(base_url)
        proc = await asyncio.create_subprocess_exec(*command, start_new_session=True)
        try:
            observed = await asyncio.wait_for(reconstruct(endpoint), startup_cap_s)
            if proc.returncode is not None:
                raise RuntimeError("engine exited before fork attestation")
            yield Fork(f"{proc.pid}:{time.monotonic_ns()}", observed, endpoint)
        finally:
            import os
            import signal

            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), 2)
            except asyncio.TimeoutError:
                pass
            # The launcher may exit before its worker processes.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await proc.wait()

    return launch


@dataclass(frozen=True)
class Probe:
    key: str
    wall_cap_s: float
    price: float
    measure: Callable[[ChatEndpoint], Awaitable[dict[str, float]]]

    def __post_init__(self):
        if (not self.key or not math.isfinite(self.wall_cap_s) or self.wall_cap_s <= 0
                or not math.isfinite(self.price) or self.price < 0):
            raise ValueError("invalid probe specification")


@dataclass(frozen=True)
class ProbeReceipt:
    probe: str
    price: float
    elapsed_s: float
    values: tuple[tuple[str, float], ...]
    error: str | None = None

    def view(self, *, visible: bool) -> dict:
        return {"probe": self.probe, "price": self.price, "executed": True,
                "result": {"values": dict(self.values), "error": self.error} if visible else None}


class PaidForks:
    """Sequential budget ledger. Factory must start, warm and attest fresh processes."""

    def __init__(self, factory: ForkFactory, parent: Parent, wall_budget_s: float):
        if not math.isfinite(wall_budget_s) or wall_budget_s <= 0:
            raise ValueError("invalid wall budget")
        self.factory, self.parent = factory, parent
        self.deadline = time.monotonic() + wall_budget_s
        self.instances: set[str] = set()
        self.receipts: list[ProbeReceipt] = []
        self._lock = asyncio.Lock()

    async def buy(self, probe: Probe) -> ProbeReceipt:
        async with self._lock:
            started = time.monotonic()
            if started + probe.wall_cap_s > self.deadline:
                raise ValueError("probe does not fit remaining wall budget")

            async def measured():
                async with self.factory(self.parent) as fork:
                    if (not fork.instance_id or fork.instance_id in self.instances
                            or fork.observed_parent != self.parent):
                        raise ValueError("parent mismatch or fork reuse")
                    self.instances.add(fork.instance_id)
                    values = tuple(sorted((await probe.measure(fork.endpoint)).items()))
                    if not values or any(not math.isfinite(value) for _, value in values):
                        raise ValueError("missing or nonfinite probe observation")
                    return values

            values, error = (), None
            try:
                values = await asyncio.wait_for(measured(), probe.wall_cap_s)
            except (ValueError, OSError, TimeoutError, asyncio.TimeoutError, KeyError, RuntimeError) as exc:
                error = f"{type(exc).__name__}: {exc}"
            receipt = ProbeReceipt(probe.key, probe.price, time.monotonic() - started, values, error)
            self.receipts.append(receipt)
            return receipt


async def information_pair(
    ledger: PaidForks, probe: Probe,
    decide: Callable[[dict], Awaitable[str]], *, informed_first: bool,
    menu: frozenset[str], decision_timeout_s: float,
) -> dict:
    """Buy once; charge both arms; send only the authorized projection to each call."""
    if not menu or not math.isfinite(decision_timeout_s) or decision_timeout_s <= 0:
        raise ValueError("invalid decision protocol")
    receipt = await ledger.buy(probe)
    output = {"probe": receipt.probe, "arms": {}}
    for visible in (informed_first, not informed_first):
        start = time.monotonic()
        error = None
        try:
            action = await asyncio.wait_for(
                decide(receipt.view(visible=visible)), decision_timeout_s
            )
            if not isinstance(action, str) or action not in menu:
                raise ValueError("action outside frozen menu")
        except (ValueError, OSError, TimeoutError, asyncio.TimeoutError, RuntimeError) as exc:
            action, error = None, type(exc).__name__
        output["arms"]["informed" if visible else "blind"] = {
            "action": action, "error": error, "probe_price": receipt.price,
            "probe_wall_s": receipt.elapsed_s, "decision_wall_s": time.monotonic() - start,
        }
    return output


def net_gain(service_delta: float, off_path_costs: tuple[float, ...], *, admissible: bool) -> float:
    """Utility in a single declared unit; inadmissible transitions retain the parent."""
    if not math.isfinite(service_delta) or any(not math.isfinite(x) or x < 0 for x in off_path_costs):
        raise ValueError("invalid utility inputs")
    return (service_delta if admissible else 0.0) - math.fsum(off_path_costs)


@dataclass(frozen=True)
class ActionEvidence:
    """Independent confirmation in a common utility unit, relative to holding."""

    service_delta: float
    transition_costs: tuple[float, ...]
    admissible: bool

    def __post_init__(self):
        net_gain(self.service_delta, self.transition_costs, admissible=self.admissible)


def decision_efficiency(
    actions: dict[str, ActionEvidence], selected: str | None, decision_costs: tuple[float, ...],
) -> dict[str, float | str | None]:
    """Score a frozen action menu; None is hold. Inadmissible actions cannot deploy.

    The hindsight oracle knows the same menu's confirmation, skips information
    costs, but pays physical transition costs. A zero denominator is retained
    as an abstention/stop task, not quietly discarded from absolute scoring.
    Charge costs actually incurred by rejected/failed attempts in
    decision_costs; accepted transition costs are already in ActionEvidence.
    """
    if selected is not None and selected not in actions:
        raise ValueError("selected action outside frozen menu")
    if any(not name for name in actions):
        raise ValueError("empty action identifier")
    candidates = {
        name: net_gain(a.service_delta, a.transition_costs, admissible=True)
        for name, a in actions.items() if a.admissible
    }
    oracle = max(0.0, *candidates.values()) if candidates else 0.0
    oracle_action = min(k for k, v in candidates.items() if v == oracle) if oracle > 0 else None
    utility = net_gain(candidates.get(selected, 0.0), decision_costs, admissible=True)
    return {"net_gain": utility, "oracle_net_gain": oracle, "oracle_action": oracle_action,
            "regret": oracle - utility, "nde": utility / oracle if oracle > 0 else None}
