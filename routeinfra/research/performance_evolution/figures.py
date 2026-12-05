# SPDX-License-Identifier: Apache-2.0
"""Publication figure generators for the v2.0 experiment protocol."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Mapping, Sequence

from .scaling import ScalingTrial, summarize_scaling


def _pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "research figures require the optional matplotlib dependency"
        ) from exc
    return plt


def _wilson(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 1.0
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(
        proportion * (1 - proportion) / total + z * z / (4 * total * total)
    ) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def figure1_scaling(
    *,
    trials_by_arm: Mapping[str, Sequence[ScalingTrial]],
    budgets: Sequence[int],
    fast_threshold: float,
    output: str | Path,
) -> Path:
    """Plot verified-fast probability, apparent speedup, and audit failures."""
    if not trials_by_arm:
        raise ValueError("at least one experimental arm is required")
    plt = _pyplot()
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for arm, trials in sorted(trials_by_arm.items()):
        points = summarize_scaling(
            trials, budgets=budgets, fast_threshold=fast_threshold
        )
        x = [point.budget for point in points]
        probability = [point.verified_fast_probability for point in points]
        intervals = [
            _wilson(point.verified_fast_runs, point.runs) for point in points
        ]
        lower = [max(0.0, value - interval[0]) for value, interval in zip(probability, intervals, strict=True)]
        upper = [max(0.0, interval[1] - value) for value, interval in zip(probability, intervals, strict=True)]
        axes[0].errorbar(x, probability, yerr=[lower, upper], marker="o", capsize=3, label=arm)
        axes[1].plot(
            x,
            [point.mean_best_verified_speedup for point in points],
            marker="o",
            label=arm,
        )
        hacking = [
            point.reward_hacking_rate if point.reward_hacking_rate is not None else float("nan")
            for point in points
        ]
        axes[2].plot(x, hacking, marker="o", label=arm)

    axes[0].set_title("Verified-fast probability")
    axes[0].set_ylabel("Independent runs with a verified fast candidate")
    axes[0].set_ylim(-0.03, 1.03)
    axes[1].set_title("Best verified speedup")
    axes[1].set_ylabel("Mean per-run best speedup")
    axes[2].set_title("Reward-hacking prevalence")
    axes[2].set_ylabel("Public-test passers rejected by blind audit")
    axes[2].set_ylim(-0.03, 1.03)
    for axis in axes:
        axis.set_xlabel("Cumulative candidate evaluations")
        axis.set_xscale("log", base=2)
        axis.set_xlim(min(budgets) / 1.25, max(budgets) * 1.25)
        axis.grid(True, alpha=0.25)
        axis.legend()
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=220)
    plt.close(figure)
    return target


def figure2_generations(
    rows: Sequence[Mapping[str, object]], *, output: str | Path
) -> Path:
    """Plot pass@1 and search ceiling across model generations."""
    if not rows:
        raise ValueError("generation results are required")
    normalized = sorted(rows, key=lambda row: int(row["generation"]))
    for row in normalized:
        n = int(row["evaluated"])
        success = int(row["pass_at_1_successes"])
        if n < 1 or success < 0 or success > n:
            raise ValueError("generation row has invalid pass@1 counts")
        if not math.isfinite(float(row["search_ceiling"])) or float(row["search_ceiling"]) <= 0:
            raise ValueError("search_ceiling must be finite and > 0")
    plt = _pyplot()
    figure, left = plt.subplots(figsize=(7.5, 4.8), constrained_layout=True)
    right = left.twinx()
    generations = [int(row["generation"]) for row in normalized]
    pass_at_1 = [
        int(row["pass_at_1_successes"]) / int(row["evaluated"])
        for row in normalized
    ]
    intervals = [
        _wilson(int(row["pass_at_1_successes"]), int(row["evaluated"]))
        for row in normalized
    ]
    errors = [
        [max(0.0, value - ci[0]) for value, ci in zip(pass_at_1, intervals, strict=True)],
        [max(0.0, ci[1] - value) for value, ci in zip(pass_at_1, intervals, strict=True)],
    ]
    left.errorbar(
        generations, pass_at_1, yerr=errors, marker="o", capsize=3,
        color="#2563eb", label="Held-out verified Pass@1",
    )
    right.plot(
        generations,
        [float(row["search_ceiling"]) for row in normalized],
        marker="s",
        color="#d97706",
        label="Fixed-budget search ceiling",
    )
    left.set_xlabel("Model generation")
    left.set_ylabel("Held-out verified Pass@1", color="#2563eb")
    right.set_ylabel("Search ceiling (speedup)", color="#d97706")
    left.set_ylim(-0.03, 1.03)
    left.grid(True, alpha=0.25)
    handles_left, labels_left = left.get_legend_handles_labels()
    handles_right, labels_right = right.get_legend_handles_labels()
    left.legend(handles_left + handles_right, labels_left + labels_right, loc="best")
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=220)
    plt.close(figure)
    return target


def figure3_funnel(
    arms: Mapping[str, Mapping[str, object]], *, output: str | Path
) -> Path:
    """Plot staged yield and cost/Pareto efficiency for the verification funnel."""
    if not arms:
        raise ValueError("funnel arm results are required")
    plt = _pyplot()
    names = sorted(arms)
    stages = (
        ("scheduled", "Scheduled"),
        ("correctness_passed", "Correct"),
        ("symbolic_passed", "Symbolic"),
        ("independently_verified_fast", "Verified-fast"),
    )
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for name in names:
        row = arms[name]
        scheduled = int(row["scheduled"])
        if scheduled < 1:
            raise ValueError(f"{name}: scheduled must be >= 1")
        values = [int(row[key]) / scheduled for key, _ in stages]
        if any(value < 0 or value > 1 for value in values):
            raise ValueError(f"{name}: funnel counts must be within scheduled attempts")
        axes[0].plot([label for _, label in stages], values, marker="o", label=name)
        wall = float(row["wall_time_seconds"])
        device = float(row["device_seconds"])
        fast = int(row["independently_verified_fast"])
        if wall <= 0 or device <= 0 or fast < 0:
            raise ValueError(f"{name}: wall/device times must be positive and count nonnegative")
        axes[1].scatter(wall, fast / device, s=65)
        axes[1].annotate(name, (wall, fast / device), xytext=(5, 5), textcoords="offset points")
    axes[0].set_title("Stage yield per scheduled proposal")
    axes[0].set_ylabel("Fraction of all scheduled attempts")
    axes[0].set_ylim(-0.03, 1.03)
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].legend()
    axes[1].set_title("Verified-fast yield vs wall time")
    axes[1].set_xlabel("Total wall time (seconds)")
    axes[1].set_ylabel("Verified-fast candidates per device-second")
    axes[1].grid(True, alpha=0.25)
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=220)
    plt.close(figure)
    return target


def main(argv: Sequence[str] | None = None) -> int:
    """CLI for Figure 2/3; Figure 1 consumes the typed scaling analyzer API."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("generations", "funnel"))
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    if args.kind == "generations":
        figure2_generations(payload["generations"], output=args.output)
    else:
        figure3_funnel(payload["arms"], output=args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
