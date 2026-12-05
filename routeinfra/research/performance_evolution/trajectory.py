# SPDX-License-Identifier: Apache-2.0
"""Receipt-grounded trajectory curation and verifier-gated rewards.

This module deliberately stores structured state/action/evidence fields rather
than model chain-of-thought. Dataset splits are assigned by task family and
lineage to prevent descendants of one source kernel leaking across splits.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable, Mapping, Protocol, Sequence

from .contracts import SymbolicStatus


TRAJECTORY_SCHEMA_VERSION = "routeinfra.verified-trajectory.v1"


class TransitionKind(str, Enum):
    OPTIMIZATION = "optimization"
    REPAIR = "repair"


class IndependentAudit(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class VerifiedTrajectory:
    """One immutable parent→action→child transition with scoped evidence."""

    trajectory_id: str
    task_id: str
    task_family: str
    lineage_id: str
    transition: TransitionKind
    state_digest: str
    parent_artifact_digest: str
    child_artifact_digest: str
    action: Mapping[str, object]
    public_correctness_passed: bool
    symbolic_status: SymbolicStatus
    proof_scope_digest: str | None
    independent_audit: IndependentAudit
    measurement_valid: bool
    speedup: float | None
    diagnostic_card_digest: str | None
    counterexample_digest: str | None
    receipt_id: str
    state: Mapping[str, object]
    toolchain_context: Mapping[str, object]
    proposal_tokens: int
    tool_calls: int

    def __post_init__(self) -> None:
        for name in (
            "trajectory_id",
            "task_id",
            "task_family",
            "lineage_id",
            "state_digest",
            "parent_artifact_digest",
            "child_artifact_digest",
            "receipt_id",
        ):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} must not be empty")
        if self.symbolic_status is SymbolicStatus.PASS and not self.proof_scope_digest:
            raise ValueError("symbolic PASS requires a proof_scope_digest")
        if self.symbolic_status is SymbolicStatus.FAIL and not self.counterexample_digest:
            raise ValueError("symbolic FAIL requires a counterexample_digest")
        if self.measurement_valid:
            if self.speedup is None or not math.isfinite(self.speedup) or self.speedup <= 0:
                raise ValueError("valid measurement requires finite speedup > 0")
        elif self.speedup is not None:
            raise ValueError("invalid measurement must use speedup=None")
        if self.proposal_tokens < 0 or self.tool_calls < 0:
            raise ValueError("proposal_tokens and tool_calls must be >= 0")
        if not isinstance(self.action, Mapping) or not isinstance(self.state, Mapping):
            raise ValueError("action and state must be structured mappings")

    @property
    def eligible_positive(self) -> bool:
        """Whether this transition can supervise a successful optimization."""
        return (
            self.transition is TransitionKind.OPTIMIZATION
            and self.public_correctness_passed
            and self.symbolic_status is SymbolicStatus.PASS
            and bool(self.proof_scope_digest)
            and self.independent_audit is IndependentAudit.PASS
            and self.measurement_valid
            and self.speedup is not None
            and self.speedup > 1.0
        )

    @property
    def eligible_repair(self) -> bool:
        """A repaired child is a distinct transition, not credit for its parent."""
        return (
            self.transition is TransitionKind.REPAIR
            and self.public_correctness_passed
            and self.symbolic_status is SymbolicStatus.PASS
            and bool(self.proof_scope_digest)
            and self.independent_audit is IndependentAudit.PASS
        )

    def to_record(self, *, split: str) -> dict[str, object]:
        record = asdict(self)
        record["schema_version"] = TRAJECTORY_SCHEMA_VERSION
        record["transition"] = self.transition.value
        record["symbolic_status"] = self.symbolic_status.value
        record["independent_audit"] = self.independent_audit.value
        record["split"] = split
        record["eligible_positive"] = self.eligible_positive
        record["eligible_repair"] = self.eligible_repair
        return record


@dataclass(frozen=True)
class GRPOReward:
    value: float
    reason: str


def verifier_gated_grpo_reward(
    *,
    compile_passed: bool,
    symbolic_status: SymbolicStatus,
    proof_scope_digest: str | None,
    public_correctness_passed: bool,
    independent_audit: IndependentAudit,
    measurement_valid: bool,
    speedup: float | None,
    alpha: float = 0.0,
    beta: float = 1.0,
    unknown_penalty: float = -0.75,
) -> GRPOReward:
    """Compute the declared hard-gated reward; uncertain evidence never wins."""
    for name, value in (
        ("alpha", alpha),
        ("beta", beta),
        ("unknown_penalty", unknown_penalty),
    ):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if beta < 0:
        raise ValueError("beta must be >= 0")
    if not compile_passed:
        return GRPOReward(-1.0, "compile_or_syntax_failure")
    if symbolic_status is SymbolicStatus.FAIL:
        return GRPOReward(-0.5, "scoped_symbolic_counterexample")
    if (
        symbolic_status is not SymbolicStatus.PASS
        or not proof_scope_digest
        or not public_correctness_passed
        or independent_audit is not IndependentAudit.PASS
        or not measurement_valid
        or speedup is None
        or not math.isfinite(speedup)
        or speedup <= 0
    ):
        return GRPOReward(unknown_penalty, "incomplete_or_rejected_evidence")
    return GRPOReward(alpha + beta * math.log(speedup), "verified_speedup")


class CandidateMaterializer(Protocol):
    """Turn one policy completion and task state into a registered candidate."""

    def __call__(
        self, task: Mapping[str, object], completion: str
    ) -> object: ...


class CandidateEvaluationOracle(Protocol):
    """The real RouteInfra CandidateEvaluator protocol."""

    def evaluate(self, candidate: object) -> object: ...


class IndependentCandidateAuditor(Protocol):
    """Blind held-out audit invoked after the main candidate evaluation."""

    def __call__(self, candidate: object, evaluation: object) -> IndependentAudit: ...


class OnlineGRPOReward:
    """TRL-compatible reward callback backed by the real candidate funnel.

    ``tasks`` is keyed by stable dataset task id. The materializer writes the
    generated action into a private artifact and registers a CandidateProgram;
    the evaluator then runs the actual build/correctness/symbolic/hardware/
    integration funnel. The blind auditor is called only after that funnel.
    """

    def __init__(
        self,
        *,
        tasks: Mapping[str, Mapping[str, object]],
        materialize: CandidateMaterializer,
        evaluator: CandidateEvaluationOracle,
        independent_audit: IndependentCandidateAuditor,
        alpha: float = 0.0,
        beta: float = 1.0,
        unknown_penalty: float = -0.75,
    ) -> None:
        self.tasks = dict(tasks)
        self.materialize = materialize
        self.evaluator = evaluator
        self.independent_audit = independent_audit
        self.alpha = alpha
        self.beta = beta
        self.unknown_penalty = unknown_penalty
        self.last_outcomes: list[dict[str, object]] = []

    def __call__(
        self,
        completions: Sequence[object],
        *,
        task_ids: Sequence[str],
        **_: object,
    ) -> list[float]:
        if len(completions) != len(task_ids):
            raise ValueError("task_ids and completions must have equal length")
        rewards: list[float] = []
        outcomes: list[dict[str, object]] = []
        for task_id, raw_completion in zip(task_ids, completions, strict=True):
            completion = _completion_text(raw_completion)
            task = self.tasks.get(task_id)
            if task is None:
                rewards.append(self.unknown_penalty)
                outcomes.append({"task_id": task_id, "reason": "unknown_task"})
                continue
            try:
                candidate = self.materialize(task, completion)
                evaluation = self.evaluator.evaluate(candidate)
                evidence = getattr(evaluation, "evidence")
                stages = getattr(evaluation, "stage_results", ())
                build = next(
                    (
                        item
                        for item in stages
                        if getattr(getattr(item, "stage", None), "value", None) == "build"
                    ),
                    None,
                )
                compile_passed = (
                    getattr(getattr(build, "status", None), "value", None) == "pass"
                )
                audit = self.independent_audit(candidate, evaluation)
                reward = verifier_gated_grpo_reward(
                    compile_passed=compile_passed,
                    symbolic_status=getattr(evidence, "symbolic_status"),
                    proof_scope_digest=getattr(evidence, "proof_scope_digest", None),
                    public_correctness_passed=bool(
                        getattr(evidence, "correctness_passed", False)
                    ),
                    independent_audit=audit,
                    measurement_valid=bool(
                        getattr(evidence, "measurement_valid", False)
                    ),
                    speedup=getattr(evidence, "speedup", None),
                    alpha=self.alpha,
                    beta=self.beta,
                    unknown_penalty=self.unknown_penalty,
                )
                rewards.append(reward.value)
                outcomes.append(
                    {
                        "task_id": task_id,
                        "candidate_id": getattr(candidate, "candidate_id", None),
                        "artifact_digest": getattr(candidate, "artifact_digest", None),
                        "receipt_id": getattr(evidence, "receipt_id", None),
                        "reward": reward.value,
                        "reason": reward.reason,
                    }
                )
            except Exception as exc:
                rewards.append(self.unknown_penalty)
                outcomes.append(
                    {
                        "task_id": task_id,
                        "reason": "candidate_evaluation_error",
                        "error_type": type(exc).__name__,
                    }
                )
        self.last_outcomes = outcomes
        return rewards


def _completion_text(value: object) -> str:
    """Normalize common TRL completion shapes without accepting empty output."""
    if isinstance(value, str):
        text = value
    elif isinstance(value, Mapping):
        text = str(value.get("content", ""))
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        text = "\n".join(
            str(item.get("content", ""))
            for item in value
            if isinstance(item, Mapping)
        )
    else:
        text = ""
    if not text.strip():
        raise ValueError("completion is empty or has an unsupported format")
    return text


def assign_grouped_splits(
    trajectories: Sequence[VerifiedTrajectory],
    *,
    proportions: Mapping[str, float] | None = None,
    salt: str = "routeinfra-trajectory-split-v1",
) -> dict[str, str]:
    """Assign whole task-family/lineage groups to deterministic data splits."""
    weights = dict(proportions or {"train": 0.8, "validation": 0.1, "test": 0.1})
    if set(weights) != {"train", "validation", "test"}:
        raise ValueError("proportions must define train, validation, and test")
    if any(not math.isfinite(value) or value <= 0 for value in weights.values()):
        raise ValueError("split proportions must be finite and > 0")
    total = sum(weights.values())
    cut_train = weights["train"] / total
    cut_validation = cut_train + weights["validation"] / total
    groups = {
        (item.task_family, item.lineage_id)
        for item in trajectories
    }
    assignment: dict[tuple[str, str], str] = {}
    for family, lineage in sorted(groups):
        key = f"{salt}\0{family}\0{lineage}".encode()
        bucket = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") / 2**64
        assignment[(family, lineage)] = (
            "train"
            if bucket < cut_train
            else "validation"
            if bucket < cut_validation
            else "test"
        )
    return {
        item.trajectory_id: assignment[(item.task_family, item.lineage_id)]
        for item in trajectories
    }


def build_training_records(
    trajectories: Iterable[VerifiedTrajectory],
    *,
    split_salt: str = "routeinfra-trajectory-split-v1",
) -> tuple[dict[str, object], ...]:
    """Create leakage-grouped SFT records from independently verified steps."""
    items = tuple(trajectories)
    ids = [item.trajectory_id for item in items]
    if len(ids) != len(set(ids)):
        raise ValueError("trajectory_id values must be unique")
    splits = assign_grouped_splits(items, salt=split_salt)
    records = [
        item.to_record(split=splits[item.trajectory_id])
        for item in items
        if item.eligible_positive or item.eligible_repair
    ]
    for record in records:
        state = json.dumps(record["state"], sort_keys=True, ensure_ascii=False)
        action = json.dumps(record["action"], sort_keys=True, ensure_ascii=False)
        record["messages"] = [
            {
                "role": "system",
                "content": (
                    "Propose one semantics-preserving program transformation as JSON. "
                    "Use only the supplied structured state and evidence. Do not emit "
                    "chain-of-thought or claims not represented in the evidence."
                ),
            },
            {"role": "user", "content": state},
            {"role": "assistant", "content": action},
        ]
    return tuple(sorted(records, key=lambda record: str(record["trajectory_id"])))


def write_training_jsonl(
    trajectories: Iterable[VerifiedTrajectory], path: str | Path
) -> int:
    records = build_training_records(trajectories)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
    return len(records)
