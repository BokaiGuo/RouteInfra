#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Plot fixed-cohort tradeoffs and opportunity-label disagreement."""
import argparse
from pathlib import Path

from audit_cuda_switch_support_coverage import audit


def plot(archive):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = audit(archive)
    labels = {
        "in_support": "In support",
        "near_outside": "Near outside",
        "far_historical_positive_neighborhood": "Far: historical positive",
        "far_negative_control_region": "Far: contrast",
    }
    arms = {
        "incumbent_only": "No probe",
        "optimistic_gate": "Optimistic",
        "raw_ev_extrapolation": "Raw k=3",
        "support_aware_ev_gate": "Support-aware",
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, method, title in zip(axes, ("legacy_confirmation", "direct_pair"),
                                 ("Legacy confirmation", "Direct pair sensitivity")):
        for index, (arm, label) in enumerate(arms.items()):
            ax.barh([i + 0.17 * index for i in range(len(labels))],
                    [data[method][c][arm]["mean_net_ms"] for c in labels], 0.16, label=label)
        ax.axvline(0, color="0.4", linewidth=0.7)
        ax.set_title(title)
        ax.set_xlabel("Mean incremental net (ms/scenario)")
    axes[0].set_yticks([i + 0.255 for i in range(len(labels))], labels.values())
    axes[0].invert_yaxis()
    axes[1].legend(loc="lower right", fontsize="small")
    fig.savefig(archive / "Figure_1.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    bottom = [0] * len(labels)
    for key, label in (("both", "Both"), ("legacy_only", "Legacy only"), ("direct_only", "Direct only")):
        values = [data["label_agreement"][c][key] for c in labels]
        ax.barh(list(labels.values()), values, left=bottom, label=label)
        bottom = [a + b for a, b in zip(bottom, values)]
    ax.invert_yaxis()
    ax.set_xlabel("Scenarios labeled payable (shared horizons, not independent trials)")
    ax.legend()
    fig.savefig(archive / "Figure_2.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    plot(parser.parse_args().archive)
