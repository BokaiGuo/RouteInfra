from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_sglang_retention_forecast import FORECASTS, LENGTHS, MS, PHASES, action, audit, step_length


def test_policy_fails_closed_on_unknown_without_receiving_outcome():
    assert [action("conditional", f) for f in FORECASTS] == ["gpu", "host", "host"]
    assert action("conditional", "unrecognized") == "host"
    assert all(action("always", f) == "gpu" and action("never", f) == "host" for f in FORECASTS)


def test_false_safe_is_counted_and_costs_are_not_credited_to_a_reset():
    n, outcome, forecast = LENGTHS[0], "victim_returns", FORECASTS[0]
    rows = {}
    for policy in ("always", "never", "conditional"):
        arm = action(policy, forecast)
        steps = {}
        for i, phase in enumerate(PHASES):
            due = i * 165 * MS
            length = step_length(n, outcome, phase)
            runtime = 5 if phase == "peer" and arm == "gpu" else 2
            steps[phase] = dict(token=i, length=length, due_ns=due, submitted_ns=due,
                first_ns=due + MS, completed_ns=due + runtime * MS,
                output_digest="match", cached_tokens=length - 16)
        rows[policy] = dict(arm=arm, steps=steps, update_ms=.25, decision_ms=.125)
    result = audit(rows, n, outcome, forecast)
    assert result["valid"] and result["conditional_cascade"]
    assert result["versus_never_ms"] == -3.375
    assert result["versus_always_ms"] == -.125
    assert result["same_action_noise_ms"] == 0
