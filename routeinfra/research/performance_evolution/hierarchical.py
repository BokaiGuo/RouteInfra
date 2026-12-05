# SPDX-License-Identifier: Apache-2.0
"""Hierarchical macro-planning and micro-level adversarial validation.

The macro layer consumes verified transformation traces and learns a
continuation value: the best terminal reward observed from each intermediate
state.  The micro layer synthesizes bounded adversarial inputs for explicitly
declared implementation assumptions.  It is intentionally not a generic C,
CUDA, or PTX symbolic executor.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


HIERARCHICAL_SCHEMA_VERSION = "routeinfra.hierarchical-evidence.v1"


@dataclass(frozen=True)
class MacroTransition:
    """One macro schedule step with receipt-bound terminal evidence."""

    task_family: str
    lineage_id: str
    run_id: str
    step: int
    state: tuple[float, ...]
    action: str
    verified: bool
    terminal_speedup: float | None
    receipt_id: str

    def __post_init__(self) -> None:
        if not all((self.task_family, self.lineage_id, self.run_id, self.action, self.receipt_id)):
            raise ValueError("macro transition identity fields must be non-empty")
        if self.step < 0:
            raise ValueError("step must be >= 0")
        if not self.state or any(not math.isfinite(value) for value in self.state):
            raise ValueError("state must contain finite features")
        if self.verified:
            if (
                self.terminal_speedup is None
                or not math.isfinite(self.terminal_speedup)
                or self.terminal_speedup <= 0
            ):
                raise ValueError("verified transitions require a finite positive speedup")
        elif self.terminal_speedup is not None:
            raise ValueError("unverified transitions must not carry a speedup")


@dataclass(frozen=True)
class PotentialExample:
    """Hindsight value label for a macro state-action transition."""

    transition: MacroTransition
    target_log_speedup: float


def hindsight_potential_examples(
    transitions: Sequence[MacroTransition],
) -> tuple[PotentialExample, ...]:
    """Relabel each step with the best verified future terminal speedup.

    Unverified branches remain in the dataset with a zero (baseline) target
    only when no verified descendant exists. A failed intermediate step does
    not erase credit from a later verified descendant in the same lineage.
    """
    grouped: dict[tuple[str, str], list[MacroTransition]] = {}
    for item in transitions:
        grouped.setdefault((item.task_family, item.run_id), []).append(item)

    examples: list[PotentialExample] = []
    for path in grouped.values():
        ordered = sorted(path, key=lambda item: item.step)
        if len({item.step for item in ordered}) != len(ordered):
            raise ValueError("a macro run cannot contain duplicate step numbers")
        best_future = 1.0
        targets: dict[int, float] = {}
        for item in reversed(ordered):
            if item.verified:
                best_future = max(best_future, float(item.terminal_speedup))
            targets[item.step] = math.log(best_future)
        examples.extend(
            PotentialExample(item, targets[item.step]) for item in ordered
        )
    return tuple(sorted(examples, key=lambda row: (
        row.transition.task_family, row.transition.run_id, row.transition.step
    )))


@dataclass(frozen=True)
class GroupedPotentialSplit:
    """Lineage-disjoint indices for fitting and evaluating a potential model."""

    train: tuple[int, ...]
    validation: tuple[int, ...]
    test: tuple[int, ...]


def grouped_potential_split(
    examples: Sequence[PotentialExample],
    *,
    train_fraction: float = 0.7,
    validation_fraction: float = 0.15,
    salt: str = "routeinfra-mprm-split-v1",
) -> GroupedPotentialSplit:
    """Deterministically split whole task-family/lineage groups."""
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("split fractions must be in (0, 1)")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train and validation fractions must sum to less than one")
    groups = sorted({
        (row.transition.task_family, row.transition.lineage_id)
        for row in examples
    })
    assignments: dict[tuple[str, str], str] = {}
    for family, lineage in groups:
        digest = hashlib.sha256(
            f"{salt}\0{family}\0{lineage}".encode()
        ).digest()
        bucket = int.from_bytes(digest[:8], "big") / 2**64
        assignments[(family, lineage)] = (
            "train" if bucket < train_fraction
            else "validation" if bucket < train_fraction + validation_fraction
            else "test"
        )
    indices: dict[str, list[int]] = {"train": [], "validation": [], "test": []}
    for index, row in enumerate(examples):
        split = assignments[(row.transition.task_family, row.transition.lineage_id)]
        indices[split].append(index)
    return GroupedPotentialSplit(
        tuple(indices["train"]), tuple(indices["validation"]), tuple(indices["test"])
    )


@dataclass(frozen=True)
class AdversarialInput:
    """A solver-generated scalar input targeting a declared code assumption."""

    value: int
    assumption: str
    vector_width: int
    solver: str
    constraint_digest: str


def synthesize_adversarial_integer(
    *,
    assumption: str,
    vector_width: int,
    minimum: int = 1,
    maximum: int = 4096,
    python_executable: str | Path | None = None,
) -> AdversarialInput:
    """Find the smallest bounded integer violating a declared vector precondition.

    Supported assumptions are deliberately explicit: ``multiple_of_width``
    targets missing vector tails, while ``aligned_to_width`` targets alignment
    assumptions. A returned integer is a test candidate, not a proof that a
    particular implementation is incorrect.
    """
    if assumption not in {"multiple_of_width", "aligned_to_width"}:
        raise ValueError(f"unsupported adversarial assumption: {assumption}")
    if vector_width < 2 or minimum < 0 or maximum < minimum:
        raise ValueError("invalid width or integer bounds")
    solver_script = """
import json, sys, z3
minimum, maximum, width = map(int, sys.argv[1:])
n = z3.Int("n")
s = z3.Optimize()
s.add(n >= minimum, n <= maximum, n % width != 0)
s.minimize(n)
result = s.check()
if result != z3.sat:
    print(json.dumps({"status": str(result), "version": z3.get_version_string()}))
else:
    print(json.dumps({
        "status": "sat",
        "value": s.model().eval(n).as_long(),
        "version": z3.get_version_string(),
    }))
"""
    executable = str(python_executable or sys.executable)
    try:
        completed = subprocess.run(
            [executable, "-c", solver_script, str(minimum), str(maximum), str(vector_width)],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
            env={},
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"could not run bounded Z3 synthesis: {exc}") from exc
    if completed.returncode != 0:
        raise RuntimeError(
            "bounded Z3 synthesis failed; configure a Python environment with z3-solver: "
            + completed.stderr[-1000:]
        )
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Z3 synthesis returned malformed output") from exc
    if result.get("status") != "sat":
        raise ValueError("no adversarial integer exists in the requested bounds")
    witness = int(result["value"])
    constraint = (
        f"{minimum} <= n <= {maximum}; n mod {vector_width} != 0; "
        f"assumption={assumption}"
    )
    return AdversarialInput(
        value=witness,
        assumption=assumption,
        vector_width=vector_width,
        solver=f"z3-{result['version']}",
        constraint_digest=f"sha256:{hashlib.sha256(constraint.encode()).hexdigest()}",
    )


def append_hardening_case(
    path: str | Path,
    case: AdversarialInput,
    *,
    candidate_digest: str,
    outcome: str,
    receipt_id: str,
) -> str:
    """Append one deduplicated, content-addressed red-team case record."""
    if not candidate_digest or not receipt_id or outcome not in {"counterexample", "survived", "unknown"}:
        raise ValueError("candidate digest, receipt, and a valid outcome are required")
    record: dict[str, object] = {
        "schema_version": HIERARCHICAL_SCHEMA_VERSION,
        "value": case.value,
        "assumption": case.assumption,
        "vector_width": case.vector_width,
        "solver": case.solver,
        "constraint_digest": case.constraint_digest,
        "candidate_digest": candidate_digest,
        "outcome": outcome,
        "receipt_id": receipt_id,
    }
    canonical = json.dumps(record, sort_keys=True, separators=(",", ":"))
    record_digest = f"sha256:{hashlib.sha256(canonical.encode()).hexdigest()}"
    record["record_digest"] = record_digest
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        for line in destination.read_text(encoding="utf-8").splitlines():
            if line.strip() and json.loads(line).get("record_digest") == record_digest:
                return record_digest
    with destination.open("a", encoding="utf-8") as output:
        output.write(json.dumps(record, sort_keys=True) + "\n")
    return record_digest


class MicroarchitecturePotential:
    """Small calibrated regressor for expected best terminal log-speedup.

    Training is intentionally optional and explicit. It uses scikit-learn's
    ExtraTrees regressor; the caller must supply lineage-disjoint splits and
    persist the split/provenance separately.
    """

    def __init__(self, *, seed: int = 20261203) -> None:
        self.seed = seed
        self._model: object | None = None
        self.feature_count: int | None = None

    def fit(self, examples: Sequence[PotentialExample], indices: Sequence[int]) -> None:
        if len(indices) < 2:
            raise ValueError("potential model needs at least two training examples")
        try:
            from sklearn.ensemble import ExtraTreesRegressor
        except ImportError as exc:
            raise RuntimeError("M-PRM fitting requires the optional scikit-learn dependency") from exc
        rows = [examples[index] for index in indices]
        feature_count = len(rows[0].transition.state)
        if any(len(row.transition.state) != feature_count for row in rows):
            raise ValueError("all M-PRM feature vectors must have equal width")
        self._model = ExtraTreesRegressor(
            n_estimators=128,
            min_samples_leaf=2,
            random_state=self.seed,
            n_jobs=1,
        )
        self._model.fit(
            [row.transition.state for row in rows],
            [row.target_log_speedup for row in rows],
        )
        self.feature_count = feature_count

    def predict(self, states: Sequence[Sequence[float]]) -> tuple[float, ...]:
        if self._model is None or self.feature_count is None:
            raise RuntimeError("M-PRM has not been fitted")
        if any(len(state) != self.feature_count for state in states):
            raise ValueError("state feature width does not match fitted M-PRM")
        return tuple(float(value) for value in self._model.predict(states))


def potential_shaping_reward(
    current_value: float,
    next_value: float,
    *,
    discount: float = 1.0,
) -> float:
    """Potential-based dense reward; terminal/task reward remains separate."""
    if not all(math.isfinite(value) for value in (current_value, next_value, discount)):
        raise ValueError("potential values and discount must be finite")
    if not 0 <= discount <= 1:
        raise ValueError("discount must be in [0, 1]")
    return discount * next_value - current_value


def summarize_rollouts(examples: Sequence[PotentialExample]) -> dict[str, object]:
    """Produce claim-bounded metadata for a potential-model dataset."""
    lineages = sorted({
        f"{row.transition.task_family}:{row.transition.lineage_id}"
        for row in examples
    })
    return {
        "schema_version": HIERARCHICAL_SCHEMA_VERSION,
        "examples": len(examples),
        "lineage_groups": len(lineages),
        "verified_steps": sum(row.transition.verified for row in examples),
        "target_log_speedup_range": (
            [
                min(row.target_log_speedup for row in examples),
                max(row.target_log_speedup for row in examples),
            ]
            if examples else None
        ),
        "claim_boundary": (
            "hindsight labels describe observed verified descendants in these "
            "rollouts; they do not establish counterfactual value or policy improvement"
        ),
    }
