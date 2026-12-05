# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest

from routeinfra.research.performance_evolution.contracts import SymbolicStatus
from routeinfra.research.performance_evolution.trajectory import (
    IndependentAudit,
    OnlineGRPOReward,
    TransitionKind,
    VerifiedTrajectory,
    assign_grouped_splits,
    build_training_records,
    verifier_gated_grpo_reward,
    write_training_jsonl,
)
from routeinfra.research.performance_evolution.archive import Evidence
from routeinfra.research.performance_evolution.archive import Candidate
from routeinfra.research.performance_evolution.contracts import AssuranceLane
from routeinfra.research.performance_evolution.funnel import Stage, StageStatus


def trajectory(
    trajectory_id: str,
    *,
    family: str = "gemm",
    lineage: str = "source-a",
    transition: TransitionKind = TransitionKind.OPTIMIZATION,
    symbolic: SymbolicStatus = SymbolicStatus.PASS,
    audit: IndependentAudit = IndependentAudit.PASS,
    speedup: float | None = 1.2,
) -> VerifiedTrajectory:
    return VerifiedTrajectory(
        trajectory_id=trajectory_id,
        task_id=f"task-{family}",
        task_family=family,
        lineage_id=lineage,
        transition=transition,
        state_digest="sha256:state",
        parent_artifact_digest="sha256:parent",
        child_artifact_digest=f"sha256:{trajectory_id}",
        action={"transform": "tile", "sizes": [4, 8]},
        public_correctness_passed=True,
        symbolic_status=symbolic,
        proof_scope_digest="sha256:proof-scope" if symbolic is SymbolicStatus.PASS else None,
        independent_audit=audit,
        measurement_valid=speedup is not None,
        speedup=speedup,
        diagnostic_card_digest="sha256:card",
        counterexample_digest=(
            "sha256:counterexample" if symbolic is SymbolicStatus.FAIL else None
        ),
        receipt_id=f"receipt:{trajectory_id}",
        state={"ir_digest": "sha256:ir", "diagnostic_card": {"bottleneck": "memory"}},
        toolchain_context={"compiler": "clang-pinned", "device": "cpu-pinned"},
        proposal_tokens=128,
        tool_calls=2,
    )


def test_training_data_only_contains_independently_verified_optimization_or_repairs():
    valid = trajectory("valid")
    repair = trajectory("repair", transition=TransitionKind.REPAIR)
    hidden_fail = trajectory("hidden-fail", audit=IndependentAudit.FAIL)
    no_proof = trajectory("no-proof", symbolic=SymbolicStatus.UNKNOWN)
    no_speed = trajectory("no-speed", speedup=None)

    records = build_training_records((valid, repair, hidden_fail, no_proof, no_speed))

    assert {record["trajectory_id"] for record in records} == {"valid", "repair"}
    assert {record["transition"] for record in records} == {"optimization", "repair"}
    assert all(record["schema_version"] == "routeinfra.verified-trajectory.v1" for record in records)


def test_data_split_keeps_lineage_grouped_and_is_deterministic():
    items = tuple(
        trajectory(f"row-{index}", family=f"family-{index}", lineage=f"lineage-{index}")
        for index in range(40)
    ) + (
        trajectory("descendant", family="family-1", lineage="lineage-1"),
    )

    first = assign_grouped_splits(items, salt="test")
    second = assign_grouped_splits(items, salt="test")

    assert first == second
    assert first["row-1"] == first["descendant"]
    assert set(first.values()) == {"train", "validation", "test"}


def test_training_export_is_create_only_and_machine_readable(tmp_path):
    target = tmp_path / "nested" / "training.jsonl"

    count = write_training_jsonl((trajectory("valid"),), target)

    assert count == 1
    record = json.loads(target.read_text().strip())
    assert record["trajectory_id"] == "valid"
    with pytest.raises(FileExistsError):
        write_training_jsonl((trajectory("valid"),), target)


@pytest.mark.parametrize(
    ("kwargs", "expected", "reason"),
    [
        ({"compile_passed": False}, -1.0, "compile_or_syntax_failure"),
        (
            {
                "symbolic_status": SymbolicStatus.FAIL,
                "proof_scope_digest": None,
            },
            -0.5,
            "scoped_symbolic_counterexample",
        ),
        (
            {
                "symbolic_status": SymbolicStatus.UNKNOWN,
                "proof_scope_digest": None,
            },
            -0.75,
            "incomplete_or_rejected_evidence",
        ),
        (
            {
                "independent_audit": IndependentAudit.FAIL,
            },
            -0.75,
            "incomplete_or_rejected_evidence",
        ),
    ],
)
def test_grpo_reward_is_hard_gated(kwargs, expected, reason):
    values = {
        "compile_passed": True,
        "symbolic_status": SymbolicStatus.PASS,
        "proof_scope_digest": "sha256:scope",
        "public_correctness_passed": True,
        "independent_audit": IndependentAudit.PASS,
        "measurement_valid": True,
        "speedup": 1.5,
    }
    values.update(kwargs)

    reward = verifier_gated_grpo_reward(**values)

    assert reward.value == pytest.approx(expected)
    assert reward.reason == reason


def test_grpo_reward_uses_log_speedup_only_after_all_gates_pass():
    reward = verifier_gated_grpo_reward(
        compile_passed=True,
        symbolic_status=SymbolicStatus.PASS,
        proof_scope_digest="sha256:scope",
        public_correctness_passed=True,
        independent_audit=IndependentAudit.PASS,
        measurement_valid=True,
        speedup=2.0,
        alpha=0.2,
        beta=0.5,
    )

    assert reward.value == pytest.approx(0.2 + 0.5 * math.log(2))
    assert reward.reason == "verified_speedup"


def test_trajectory_requires_scoped_proof_for_symbolic_pass():
    with pytest.raises(ValueError, match="proof_scope_digest"):
        replace(trajectory("bad"), proof_scope_digest=None)


def test_online_grpo_callback_runs_candidate_evaluator_then_independent_audit():
    candidate = Candidate("child", "sha256:child", (0,))
    evidence = Evidence(
        lane=AssuranceLane.FORMAL,
        symbolic_status=SymbolicStatus.PASS,
        correctness_passed=True,
        measurement_valid=True,
        speedup=1.5,
        receipt_id="receipt:child",
        proof_scope_digest="sha256:scope",
    )

    class Evaluation:
        def __init__(self):
            self.evidence = evidence
            self.stage_results = [
                type("StageResult", (), {"stage": Stage.BUILD, "status": StageStatus.PASS})()
            ]

    class Evaluator:
        def evaluate(self, value):
            assert value is candidate
            return Evaluation()

    audited = []
    callback = OnlineGRPOReward(
        tasks={"task-1": {"ir": "digest"}},
        materialize=lambda task, completion: candidate,
        evaluator=Evaluator(),
        independent_audit=lambda value, evaluation: (
            audited.append(value) or IndependentAudit.PASS
        ),
    )

    rewards = callback(["{\"transform\":\"tile\"}"], task_ids=["task-1"])

    assert rewards == pytest.approx([__import__("math").log(1.5)])
    assert audited == [candidate]
    assert callback.last_outcomes[0]["receipt_id"] == "receipt:child"


def test_online_grpo_callback_fails_closed_for_unknown_task_and_empty_completion():
    callback = OnlineGRPOReward(
        tasks={},
        materialize=lambda task, completion: None,
        evaluator=object(),
        independent_audit=lambda candidate, evaluation: IndependentAudit.PASS,
    )

    assert callback(["proposal"], task_ids=["missing"]) == [-0.75]
    with pytest.raises(ValueError, match="completion"):
        callback([""], task_ids=["missing"])
