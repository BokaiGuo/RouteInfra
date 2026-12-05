import asyncio
import json
import threading
import time
from contextlib import asynccontextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from routeinfra.research.serving_forks import (
    ChatEndpoint, Fork, PaidForks, Parent, Probe, Reply, Stage, information_pair,
    net_gain, replay,
)
from routeinfra.research.serving_probe_policy import (
    CalibrationRow, ContextualVOI, Decision, ProbeOption, conditional_probe_rule,
    conditional_rule,
)


def test_stream_through_local_http():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert self.path == "/v1/chat/completions"
            assert body["stream_options"]["include_usage"]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(
                b'data: {"choices":[{"delta":{"content":"x"},"finish_reason":null}]}\n\n'
                b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                b'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":1}}\n\n'
                b'data: [DONE]\n\n'
            )

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            endpoint = ChatEndpoint(f"http://127.0.0.1:{server.server_port}")
            result = asyncio.run(endpoint.stream('{"max_tokens":1}'))
            assert (result.prompt_tokens, result.completion_tokens) == (5, 1)
        finally:
            server.shutdown()
            thread.join()


def test_replay_dependency_timing_and_failure():
    async def send(data):
        if data == "bad":
            raise ValueError()
        return Reply(time.monotonic(), 3, 1, "digest")

    a, tool, b, bad, blocked = asyncio.run(replay((
        Stage("a", request_json="ok", expected_tokens=3),
        Stage("tool", ("a",), tool_wait_s=.005),
        Stage("b", ("tool",), request_json="ok"),
        Stage("bad", request_json="bad"),
        Stage("blocked", ("bad",), request_json="ok"),
    ), send))
    assert tool.dispatched >= a.finished
    assert tool.finished - tool.dispatched >= .005
    assert b.dispatched >= tool.finished
    assert bad.error == "ValueError"
    assert blocked.error == "dependency_failed"


def test_information_pair_uses_same_probe_and_hides_result():
    parent = Parent("config", "trace", "warm", "state")
    calls = []

    @asynccontextmanager
    async def factory(p):
        assert p == parent
        calls.append("fork")
        yield Fork("one", parent, ChatEndpoint("http://localhost"))

    async def measure(_):
        return {"queue_fraction": .7}

    async def decide(view):
        return "prefill" if view["result"] else "keep"

    ledger = PaidForks(factory, parent, 30)
    result = asyncio.run(information_pair(
        ledger, Probe("phase", 1, 2, measure), decide,
        informed_first=True, menu=frozenset({"prefill", "keep"}), decision_timeout_s=1,
    ))
    assert calls == ["fork"]
    assert result["arms"]["informed"]["action"] == "prefill"
    assert result["arms"]["blind"]["action"] == "keep"
    assert {arm["probe_price"] for arm in result["arms"].values()} == {2}
    assert "elapsed_s" not in ledger.receipts[0].view(visible=False)


@pytest.mark.parametrize("wrong_parent", [True, False])
def test_parent_mismatch_or_timeout_still_charged(wrong_parent):
    parent = Parent("c", "t", "w", "s")

    @asynccontextmanager
    async def factory(_):
        yield Fork("one", Parent("c", "t", "w", "bad") if wrong_parent else parent,
                   ChatEndpoint("http://localhost"))

    async def measure(_):
        await asyncio.sleep(1)
        return {"value": 1}

    ledger = PaidForks(factory, parent, 1)
    receipt = asyncio.run(ledger.buy(Probe("phase", .01, 4, measure)))
    assert (receipt.values, receipt.price) == ((), 4)
    assert receipt.error
    assert receipt.view(visible=False)["result"] is None
    assert net_gain(50, (receipt.price, 2), admissible=False) == -6


def test_conditional_rule_stops_when_gain_cannot_cover_switch():
    kwargs = dict(queue_fraction=.7, kv_fraction=.1,
                  savings_per_workflow={"prefill": 2}, transition_cost={"prefill": 8},
                  allowed=frozenset({"prefill"}), threshold=.4, separation=.1)
    assert conditional_rule(remaining=3, **kwargs).key == "keep"
    assert conditional_rule(remaining=10, **kwargs).key == "prefill"


def test_contextual_baseline_buys_cheap_discriminating_probe_only():
    rows = tuple(
        CalibrationRow(f"{kind}{i}", (0.,), (("phase", kind), ("gpu", kind)),
                       (("prefill", 10. if kind == "queue" else -12.),
                        ("kv", 10. if kind == "reload" else -12.)))
        for kind in ("queue", "reload") for i in range(3)
    )
    policy = ContextualVOI(rows)
    kwargs = dict(family="holdout", context=(0.,), allowed=frozenset({"prefill", "kv"}),
                  probes={"phase": ProbeOption(1, 2), "gpu": ProbeOption(3, 2)})
    assert policy.choose(observed={}, remaining_wall_s=3, **kwargs).key == "phase"
    assert policy.choose(observed={"phase": "reload"}, remaining_wall_s=3, **kwargs).key == "kv"
    assert policy.choose(observed={}, remaining_wall_s=1, **kwargs).key == "keep"
    with pytest.raises(ValueError, match="calibration"):
        policy.choose(observed={}, remaining_wall_s=3, **dict(kwargs, family="queue0"))


def test_rule_only_escalates_for_ambiguous_profitable_information():
    keep = Decision("action", "keep", 0)
    kwargs = dict(phase_value=2, hardware_value=4, remaining_wall_s=3,
                  probes={"phase": ProbeOption(1, 2), "hardware": ProbeOption(3, 2)})
    assert conditional_probe_rule(keep, observed=frozenset(), ambiguous=True, **kwargs).key == "phase"
    phase = frozenset({"phase"})
    assert conditional_probe_rule(keep, observed=phase, ambiguous=False, **kwargs) == keep
    assert conditional_probe_rule(keep, observed=phase, ambiguous=True, **kwargs).key == "hardware"
