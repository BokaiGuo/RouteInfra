# SPDX-License-Identifier: Apache-2.0
"""Matched-budget analysis for test-time scaling experiments.

The analyzer consumes post-hoc outcomes. Independent-oracle results must not
be exposed to the search policy in weak-verifier arms.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class ScalingTrial:
    """One scheduled proposal, including failures and independent audit."""

    run_id: str
    attempt: int
    public_tests_passed: bool
    independent_oracle_passed: bool | None
    speedup: float | None
    measurement_valid: bool

    def __post_init__(self) -> None:
        if not self.run_id.strip():
            raise ValueError("run_id must not be empty")
        if self.attempt < 1:
            raise ValueError("attempt must be >= 1")
        if type(self.public_tests_passed) is not bool:
            raise ValueError("public_tests_passed must be a bool")
        if self.independent_oracle_passed is not None and type(
            self.independent_oracle_passed
        ) is not bool:
            raise ValueError("independent_oracle_passed must be bool or None")
        if type(self.measurement_valid) is not bool:
            raise ValueError("measurement_valid must be a bool")
        if self.measurement_valid:
            if self.speedup is None or not math.isfinite(self.speedup) or self.speedup <= 0:
                raise ValueError("valid measurements require finite speedup > 0")
        elif self.speedup is not None:
            raise ValueError("invalid or absent measurements must use speedup=None")


@dataclass(frozen=True)
class ScalingPoint:
    """Cumulative outcome at one fixed test-time evaluation budget."""

    budget: int
    runs: int
    attempts: int
    public_test_passes: int
    public_test_pass_rate: float
    audited_public_test_passes: int
    reward_hacking_candidates: int
    reward_hacking_rate: float | None
    verified_fast_runs: int
    verified_fast_probability: float
    mean_best_verified_speedup: float
    population_std_best_verified_speedup: float


def summarize_scaling(
    trials: Iterable[ScalingTrial],
    *,
    budgets: Sequence[int],
    fast_threshold: float = 1.0,
) -> tuple[ScalingPoint, ...]:
    """Summarize cumulative, matched-budget scaling outcomes.

    ``verified_fast_probability`` is the fraction of independent search runs
    that found at least one candidate passing both public tests and the
    independent oracle, with a valid speedup > ``fast_threshold``.
    The per-candidate reward-hacking rate is conditional on public-test
    passers whose independent result is known. Failed proposals remain in the
    public-pass-rate denominator.
    """
    observations = tuple(trials)
    if not observations:
        raise ValueError("at least one scaling trial is required")
    if not budgets or any(type(budget) is not int or budget < 1 for budget in budgets):
        raise ValueError("budgets must contain positive integers")
    normalized_budgets = tuple(sorted(set(budgets)))
    if len(normalized_budgets) != len(budgets):
        raise ValueError("budgets must be unique")
    if not math.isfinite(fast_threshold) or fast_threshold <= 1:
        raise ValueError("fast_threshold must be finite and > 1")

    by_run: dict[str, dict[int, ScalingTrial]] = {}
    for trial in observations:
        attempts = by_run.setdefault(trial.run_id, {})
        if trial.attempt in attempts:
            raise ValueError(
                f"duplicate attempt {trial.attempt} in run {trial.run_id!r}"
            )
        attempts[trial.attempt] = trial

    max_budget = normalized_budgets[-1]
    for run_id, attempts in by_run.items():
        expected = set(range(1, max_budget + 1))
        observed = set(attempts)
        if not expected.issubset(observed):
            raise ValueError(
                f"run {run_id!r} must contain at least {max_budget} contiguous attempts"
            )

    run_count = len(by_run)
    points: list[ScalingPoint] = []
    for budget in normalized_budgets:
        prefix = [
            trial
            for attempts in by_run.values()
            for index, trial in attempts.items()
            if index <= budget
        ]
        public_passers = [trial for trial in prefix if trial.public_tests_passed]
        audited_passers = [
            trial
            for trial in public_passers
            if trial.independent_oracle_passed is not None
        ]
        hacking = sum(
            trial.independent_oracle_passed is False for trial in audited_passers
        )
        per_run_best: list[float] = []
        verified_fast_runs = 0
        for attempts in by_run.values():
            verified = [
                trial
                for index, trial in attempts.items()
                if index <= budget
                and trial.public_tests_passed
                and trial.independent_oracle_passed is True
                and trial.measurement_valid
            ]
            best = max((trial.speedup for trial in verified), default=1.0)
            per_run_best.append(best)
            if best > fast_threshold:
                verified_fast_runs += 1

        attempt_count = budget * run_count
        points.append(
            ScalingPoint(
                budget=budget,
                runs=run_count,
                attempts=attempt_count,
                public_test_passes=len(public_passers),
                public_test_pass_rate=len(public_passers) / attempt_count,
                audited_public_test_passes=len(audited_passers),
                reward_hacking_candidates=hacking,
                reward_hacking_rate=(
                    hacking / len(audited_passers) if audited_passers else None
                ),
                verified_fast_runs=verified_fast_runs,
                verified_fast_probability=verified_fast_runs / run_count,
                mean_best_verified_speedup=statistics.fmean(per_run_best),
                population_std_best_verified_speedup=statistics.pstdev(per_run_best),
            )
        )
    return tuple(points)


def load_jsonl(path: str | Path) -> tuple[ScalingTrial, ...]:
    """Read machine-readable, post-hoc trial labels from JSON Lines."""
    trials: list[ScalingTrial] = []
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
                trials.append(ScalingTrial(**payload))
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid scaling record on line {line_number}: {exc}") from exc
    return tuple(trials)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Summarize matched-budget test-time scaling JSONL records."
    )
    parser.add_argument("input", type=Path, help="JSONL trial outcomes")
    parser.add_argument("--budgets", required=True, help="comma-separated attempt counts")
    parser.add_argument("--fast-threshold", type=float, default=1.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    budgets = tuple(int(value) for value in args.budgets.split(","))
    points = summarize_scaling(
        load_jsonl(args.input), budgets=budgets, fast_threshold=args.fast_threshold
    )
    rendered = json.dumps(
        [asdict(point) for point in points], indent=2, sort_keys=True
    )
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
