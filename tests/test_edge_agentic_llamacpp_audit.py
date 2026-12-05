from pathlib import Path
import runpy

import pytest


audit = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                           "scripts/audit_edge_agentic_llamacpp.py"))["audit_turns"]


@pytest.mark.parametrize("fault", [None, "tool", "count", "context", "identity"])
def test_prompt_audit(fault):
    user = {"role": "user", "content": "input"}
    tool = {"tool_call_id": "call", "content": "recorded"}
    trace = [
        dict(user, conversation_id="A", turn=1),
        dict(role="tool", conversation_id="A", turn=3, tool_results=[tool]),
    ]
    messages = [user, dict(tool, role="tool")]
    if fault == "tool":
        messages[1]["content"] = "changed"
    events = []
    for turn, prompt in [(1, [user]), (3, messages)]:
        key = dict(conversation_id="A", turn=turn, sample_uuid=str(turn))
        events.extend([
            dict(key, event_type="sample.issued", data=[None, None, None, prompt, []]),
            dict(key, event_type="sample.complete", prompt_tokens=2, completion_tokens=1),
        ])
    if fault == "identity":
        events[-1]["sample_uuid"] = "wrong"
        with pytest.raises(ValueError, match="identity"):
            audit(trace, events, lambda *_: [0, 1], 4096)
        return
    if fault == "count":
        events[-1]["prompt_tokens"] = 1
    row = audit(trace, events, lambda *_: [0, 1], 1025 if fault == "context" else 4096)[-1]
    assert row["recorded_tool_history_matches"] == (fault != "tool")
    assert row["prompt_count_matches"] == (fault != "count")
    assert row["context_has_1024_token_headroom"] == (fault != "context")
