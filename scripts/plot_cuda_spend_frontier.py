#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Plot the common-limit score and the actual spend it took to reach it."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

STYLES = {
    "receipt_rank": ("Receipt rank", "#0072B2", "o"),
    "fixed": ("Fixed order", "#D55E00", "s"),
    "cheap_first": ("Lowest reserve first", "#009E73", "^"),
    "receipt_no_reuse_gate": ("Receipt rank, no reuse gate", "#CC79A7", "D"),
    "abstain": ("Abstain", "#555555", "x"),
}


def plot(directory):
    data = json.loads((directory / "summary.json").read_text())
    protocol = json.loads((directory / "protocol.json").read_text())
    limits = sorted(data, key=float)
    for i, ylabel, key in ((1, "Mean net benefit per queue (ms)", "net_s"),
                           (2, "Mean wall-clock debit per queue (ms)", "spent_s")):
        fig, ax = plt.subplots(figsize=(6.8, 3.7), layout="constrained")
        for arm, (label, color, marker) in STYLES.items():
            ax.plot([1000 * float(k) for k in limits],
                    [1000 * data[k]["means_per_queue"][arm][key] for k in limits],
                    color=color, marker=marker, markersize=4, linewidth=1.25, label=label)
        ax.axvline(protocol["primary_limit_s"] * 1000, color="#888888", linestyle=":", linewidth=1)
        ax.axhline(0, color="#999999", linewidth=.7, zorder=0)
        ax.set(xlabel="Common completed-stage spend limit (ms)", ylabel=ylabel)
        ax.grid(axis="y", alpha=.2)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        for suffix in ("png", "pdf"):
            fig.savefig(directory / f"Figure_{i}.{suffix}", dpi=300, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    plot(parser.parse_args().directory)
