from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_sglang_retention_horizon_forecast import (
    FORECASTS,
    LENGTHS,
    OUTCOMES,
    POLICIES,
    action,
    audit_case,
    mechanism_witness,
    schedule,
)
from run_sglang_retention_externality import MS


def test_conditional_retention_abstains_on_returning_or_unknown_forecast():
    assert action("conditional", "no_earlier_return") == "gpu"
    assert action("conditional", "earlier_return") == "host"
    assert action("conditional", "unknown") == "host"
    assert action("always", "unknown") == "gpu"
    assert action("never", "no_earlier_return") == "host"


def test_four_window_schedule_returns_the_displaced_prefix_only_in_return_case():
    idle = list(schedule(LENGTHS[0], 64000, "victim_idle"))
    returning = list(schedule(LENGTHS[0], 64000, "victim_returns"))
    assert len(idle) == len(returning) == 17
    for cycle in range(4):
        prefix = f"{cycle}/"
        idle_steps = {p.removeprefix(prefix): (t, n) for p, t, n in idle if p.startswith(prefix)}
        return_steps = {p.removeprefix(prefix): (t, n) for p, t, n in returning if p.startswith(prefix)}
        assert idle_steps["peer"] == idle_steps["pressure_b"]
        assert return_steps["peer"] == return_steps["pressure_a"]
        assert idle_steps["target"] == return_steps["target"]


def test_profile_witness_requires_target_savings_and_return_cascade():
    rows, copies, coverage = {}, {}, {}
    for length in LENGTHS:
        for outcome in OUTCOMES:
            for policy in ("never", "always"):
                arm = action(policy, "unknown")
                key = f"{length}/{outcome}/profile/{policy}"
                steps = list(schedule(length, 64000 + LENGTHS.index(length) * 32, outcome))
                rows[key] = {"arm": arm, "steps": {
                    phase: {"token": token, "length": n, "cached_tokens": n - 16}
                    for phase, token, n in steps if phase != "prime"
                }}
                for phase, _, _ in steps:
                    if phase == "prime":
                        continue
                    role = phase.split("/")[1]
                    cycle = phase.split("/")[0]
                    should_read = (role == "target" and arm == "host") or (
                        role == "peer" and outcome == "victim_returns" and arm == "gpu"
                    ) or (
                        role == "target"
                        and outcome == "victim_returns"
                        and arm == "gpu"
                        and cycle == "0"
                    )
                    copy_key = f"{key}/{phase}"
                    copies[copy_key] = {"bytes": (200 << 20) if should_read else 0}
                    coverage[copy_key] = 1
    assert mechanism_witness(rows, copies, coverage)
    copies["1968/victim_returns/profile/always/0/peer"]["bytes"] = 0
    assert not mechanism_witness(rows, copies, coverage)


def test_paired_policy_audit_keeps_forecast_cells_and_checks_identical_work():
    outcome, forecast = "victim_returns", "no_earlier_return"
    root = 64100
    rows = []
    for policy in POLICIES:
        arm = action(policy, forecast)
        steps = {}
        for i, (phase, token, length) in enumerate(schedule(LENGTHS[0], root, outcome)):
            due = i * 165 * MS
            steps[phase] = dict(
                token=token,
                length=length,
                due_ns=due,
                submitted_ns=due,
                first_ns=due + MS,
                completed_ns=due + 2 * MS,
                output_digest=str(token),
                cached_tokens=length - 16,
            )
        rows.append(dict(
            policy=policy,
            arm=arm,
            outcome=outcome,
            steps=steps,
            fee_ms=0.1 if arm == "gpu" else 0,
            decision_ms=0.01 if policy == "conditional" else 0,
        ))
    result = audit_case(rows, outcome, forecast, POLICIES)
    assert result["valid"]
    assert result["conditional_cascade"]
    assert result["conditional_retains"]
    assert result["same_action_noise_ms"] == 0
    assert set(FORECASTS) == {"no_earlier_return", "earlier_return", "unknown"}
