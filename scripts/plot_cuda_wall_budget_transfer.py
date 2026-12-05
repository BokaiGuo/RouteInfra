#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Plot net gains and charged wall time for the transpose transfer."""
import argparse
import json
from pathlib import Path


def plot(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = json.loads((path / "summary.json").read_text())
    hs = sorted(data, key=int)
    labels = ["Abstain", "Fixed / cheap first", "Receipt rank", "Receipt, no reuse gate"]
    arms = ["abstain", "fixed", "receipt_rank", "receipt_no_reuse_gate"]
    colors = ["#666666", "#E69F00", "#0072B2", "#CC79A7"]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.4, 3.5), layout="constrained")
    for i, arm in enumerate(arms):
        ax.plot(range(len(hs)), [data[h][arm]["mean_ms"] for h in hs], marker="o",
                color=colors[i], label=labels[i], linestyle="--" if i == 3 else "-")
    ax.axhline(0, color="0.8", linewidth=.8)
    ax.set_xticks(range(len(hs)), [f"{int(h)//1000}k" for h in hs])
    ax.set(xlabel="Expected kernel reuses", ylabel="Mean net value (ms/scenario)")
    ax.legend(frameon=False, loc="upper left")
    for ext in ("png", "pdf"):
        fig.savefig(path / f"Figure_1.{ext}", dpi=300)
    plt.close(fig)

    protocol = json.loads((path / "protocol.json").read_text())
    cells = data[hs[-1]]
    fig, ax = plt.subplots(figsize=(5.2, 2.7), layout="constrained")
    names = labels[1:3]
    short = [cells[a]["mean_short_s_per_queue"] for a in arms[1:3]]
    full = [cells[a]["mean_full_s_per_queue"] for a in arms[1:3]]
    ax.barh(names, short, color="#56B4E9", label="Short")
    ax.barh(names, full, left=short, color="#E69F00", label="Confirmation")
    ax.axvline(protocol["budget_s_per_seed_horizon"], color="0.3", linestyle=":", label="Common cap")
    ax.set(xlim=(0, .72), xlabel="Charged wall time per queue (s), 512k reuses")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.2), ncol=3)
    for ext in ("png", "pdf"):
        fig.savefig(path / f"Figure_2.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    plot(parser.parse_args().archive)
