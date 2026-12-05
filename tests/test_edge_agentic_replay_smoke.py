import json
from pathlib import Path
import runpy

import pytest


audit = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                           "scripts/run_edge_agentic_replay_smoke.py"))["audit"]


@pytest.mark.parametrize("failure", [None, "wait", "cap", "identity", "usage", "exit"])
def test_request_event_gate(tmp_path, failure):
    def write(path, value):
        path = tmp_path / path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def event(kind, turn, time_ns, **fields):
        return dict(event_type="sample." + kind, conversation_id="A", turn=turn,
                    timestamp_ns=time_ns, sample_uuid=str(turn), **fields)

    (tmp_path / "trajectory.jsonl").write_text("\n".join(map(json.dumps, [
        dict(conversation_id="A", role="user", turn=1),
        dict(conversation_id="A", role="assistant", turn=2),
        dict(conversation_id="A", role="tool", turn=3, delay_seconds=0.1),
    ])))
    events = [
        event("issued", 1, 0),
        event("complete", 1, 100, prompt_tokens=6, completion_tokens=4),
        event("issued", 3, 200 if failure == "wait" else 100_000_100),
        event("complete", 4 if failure == "identity" else 3, 200_000_000,
              prompt_tokens=None if failure == "usage" else 14,
              completion_tokens=5 if failure == "cap" else 4),
    ]
    write("process.json", {"exit_code": int(failure == "exit")})
    write("report/performance/result_summary.json", {
        "complete": True, "n_samples_succeeded": 2,
        "n_samples_failed": 0, "n_samples_dropped": 0,
    })
    write("config.yaml", {"model_params": {"max_new_tokens": 4}})
    (tmp_path / "report/events.jsonl").write_text("\n".join(map(json.dumps, events)))
    receipt = audit(tmp_path)
    assert receipt["request_event_gate_pass"] is (failure is None)
    assert receipt["prompt_token_parity_verified"] is False
