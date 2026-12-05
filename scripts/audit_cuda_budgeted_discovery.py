#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Summarize budgeted discovery, retaining shape-level dependence."""
import argparse
import json
import random
import statistics as stats
from pathlib import Path

from audit_cuda_switch_support_shift import DRAWS, SEED, interval
from run_cuda_feedback_presentation import _write_json


def audit(path):
    protocol = json.loads((path / "protocol.json").read_text())
    rows = json.loads((path / "audit.json").read_text())
    arms = protocol["arms"]
    strata = {"anchor": protocol["near_anchor"], "distant": protocol["distant"]}
    by_horizon = {}
    for h in protocol["horizons"]:
        group = [r for r in rows if r["reuse"] == h]
        by_horizon[h] = {}
        for arm, selected in arms.items():
            cells = [r for r in group if r["arm"] == arm]
            if len(cells) != len(protocol["test_sizes"]) * len(protocol["seeds"]):
                raise ValueError("incomplete campaign")
            by_horizon[h][arm] = {
                "scenarios": len(cells),
                **{k: sum(r[k] for r in cells) for k in (
                    "bought", "confirmed", "switched", "slower_switch", "unpaid_switch", "paying_headroom",
                )},
                "missed_paying": sum(r["paying_headroom"] and not r["switched"] for r in cells),
                "mean_net_ms": 1000 * stats.mean(r["net_s"] for r in cells),
                **{k: sum(r[k] for r in cells) for k in ("short_s", "full_s")},
                "selected_shapes": selected,
            }
    h = protocol["primary_horizon"]
    by_shape = {arm: {n: 1000 * stats.mean(
        r["net_s"] for r in rows if r["size"] == n and r["arm"] == arm and r["reuse"] == h
    ) for n in protocol["test_sizes"]} for arm in arms}
    contrasts = {}
    for control in ("abstain", "fixed"):
        paired = [[by_shape["receipt_local"][n] - by_shape[control][n] for n in sizes]
                  for sizes in strata.values()]
        rng = random.Random(SEED)
        draws = [stats.mean(rng.choice(values) for values in paired for _ in values) for _ in range(DRAWS)]
        contrasts[control] = {"mean_ms": stats.mean(v for values in paired for v in values),
                              "descriptive_shape_bootstrap95_ms": interval(draws)}
    return {"by_horizon": by_horizon, "primary_horizon": h, "primary_by_shape_ms": by_shape,
            "receipt_local_minus": contrasts}


def plot(path, data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    horizons = list(data["by_horizon"])
    labels = {"abstain": "Abstain", "fixed": "Fixed spacing", "receipt_local": "Receipt proximity"}
    colors = {"abstain": "#555555", "fixed": "#E69F00", "receipt_local": "#0072B2"}
    fig, ax = plt.subplots(figsize=(6, 3.2), layout="constrained")
    for arm, label in labels.items():
        ax.plot(horizons, [data["by_horizon"][h][arm]["mean_net_ms"] for h in horizons],
                marker="o", color=colors[arm], label=label)
    ax.set_xscale("log", base=2)
    ax.set_xticks(horizons, [f"{h // 1000:,}k" for h in horizons])
    ax.axvline(data["primary_horizon"], linestyle=":", color="0.7")
    ax.set(xlabel="Expected kernel reuses", ylabel="Mean net value (ms/scenario)")
    ax.legend(frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(path / f"Figure_1.{ext}", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3), layout="constrained")
    primary = data["by_horizon"][data["primary_horizon"]]
    x = [labels[a] for a in labels]
    short = [primary[a]["short_s"] for a in labels]
    ax.bar(x, short, color="#56B4E9", label="Short probe")
    ax.bar(x, [primary[a]["full_s"] for a in labels], bottom=short,
           color="#D55E00", label="Full confirmation")
    ax.set_ylabel("Charged wall time (s), primary horizon")
    ax.margins(y=0.15)
    ax.legend(frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(path / f"Figure_2.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    result = audit(args.archive)
    _write_json(args.archive / "summary.json", result)
    if args.plot:
        plot(args.archive, result)
    print(json.dumps(result["by_horizon"], indent=2))
