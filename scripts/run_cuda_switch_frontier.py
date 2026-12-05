#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Map the row-max candidate-switch frontier on unseen sizes and reuse horizons."""
from __future__ import annotations

import argparse
import random
import statistics as stats
import subprocess
from pathlib import Path

from run_cuda_feedback_presentation import ROOT, _write_json, sha256_file
from run_cuda_precall_screen import audit_outcome, observe
from run_cuda_rank_wall_reuse import acquire
from run_cuda_selective_short_probe import FULL
from run_cuda_veto_switch import update

PARENT = (1, 128)
LEAD, RIVAL = (2, 32), (2, 128)
SIZES = (2303, 2441, 2579, 2693, 2753, 2819, 2879, 2939, 2999, 3079, 3181, 3301)
HORIZONS = (8_000, 24_000, 64_000, 128_000, 256_000, 512_000, 1_024_000)
SEEDS = (31211, 31217, 31219)


def run(out: Path, arch: str, sizes: tuple[int, ...], seeds: tuple[int, ...]) -> None:
    source = ROOT / "examples/performance_evolution/row_sum_probe.cu"
    out.mkdir(parents=True, exist_ok=False)
    binary = out.resolve() / "row_max"
    command = ["nvcc", "-O3", f"-arch={arch}", "-DROUTEINFRA_ROW_MAX", str(source), "-o", str(binary)]
    subprocess.run(command, check=True, timeout=90)
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,pci.bus_id", "--format=csv,noheader"],
        text=True,
    ).strip()
    _write_json(out / "protocol.json", {
        "schema": "routeinfra.cuda-switch-frontier.v1",
        "operator": "uint32 row maximum",
        "source_sha256": sha256_file(source),
        "binary_sha256": sha256_file(binary),
        "runner_sha256": sha256_file(Path(__file__)),
        "gpu": gpu, "compile": command,
        "sizes": sizes, "horizons": HORIZONS, "seeds": seeds,
        "parent": PARENT, "lead": LEAD, "rival": RIVAL,
        "probe_samples": 6, "confirmation_pairs_per_candidate": FULL,
        "arms": ("incumbent_only", "probe_then_switch", "full_information_oracle"),
        "primary": "paired incremental net seconds versus incumbent after probe and confirmation costs",
        "scope": "fresh unseen row lengths; probe receipt reused only across counterfactual horizons for that shape/seed",
        "limitations": "single GPU/operator and fixed candidate pair; horizon rows share measurements",
    })

    # Acquire a six-sample probe at each new shape/seed. Its candidate decision
    # is frozen before either independent full-confirmation result is collected.
    order = [(n, seed) for n in sizes for seed in seeds]
    random.Random(31207).shuffle(order)
    probes = {}
    decisions = {}
    for n, seed in order:
        receipt = acquire(binary, n, (LEAD, RIVAL), seed + n, parent=PARENT)
        probes[n, seed] = receipt
        for reuse in HORIZONS:
            decisions[n, seed, reuse] = update("switch", PARENT, (LEAD, RIVAL), reuse, receipt)
    _write_json(out / "probe_receipts.json", [
        {"size": n, "seed": seed, **receipt, "effects": list(receipt["effects"].items()),
         "decisions": {str(h): decisions[n, seed, h] for h in HORIZONS}}
        for (n, seed), receipt in sorted(probes.items())
    ])

    print("Probe choices frozen; collecting independent full confirmations.", flush=True)
    confirmations = {}
    jobs = [(n, candidate, seed) for n in sizes for candidate in (LEAD, RIVAL)
            for seed in seeds]
    random.Random(31208).shuffle(jobs)
    for n, candidate, seed in jobs:
        confirmations[n, candidate, seed] = observe(
            binary, PARENT, candidate, (n,), FULL, seed + n + 17000
        )[0]
    _write_json(out / "confirmations.json", [
        {"size": n, "candidate": c, "seed": seed, "receipt": row}
        for (n, c, seed), row in sorted(confirmations.items())
    ])

    audit = []
    for n in sizes:
        for reuse in HORIZONS:
            for seed in seeds:
                lead_net = audit_outcome(confirmations[n, LEAD, seed], reuse)
                rival_net = audit_outcome(confirmations[n, RIVAL, seed], reuse)
                selected = decisions[n, seed, reuse]
                selected_net = audit_outcome(confirmations[n, selected, seed], reuse)
                fee = probes[n, seed]["wall_s"]
                oracle = max(lead_net, rival_net)
                audit.append({
                    "size": n, "reuse": reuse, "seed": seed,
                    "selected": selected, "probe_s": fee,
                    "incumbent_net_s": lead_net,
                    "rival_net_s": rival_net,
                    "probe_policy_net_s": selected_net - fee,
                    "incremental_vs_incumbent_s": selected_net - lead_net - fee,
                    "paying_switch_opportunity": rival_net - lead_net > fee,
                    "captured_paying_switch": rival_net - lead_net > fee and selected == RIVAL,
                    "oracle_net_s": oracle,
                })
    _write_json(out / "audit.json", audit)

    summary = {}
    for n in sizes:
        rows = [r for r in audit if r["size"] == n]
        summary[str(n)] = {
            "scenarios": len(rows),
            "probe_choices_lead": sum(r["selected"] == LEAD for r in rows),
            "probe_choices_rival": sum(r["selected"] == RIVAL for r in rows),
            "paying_opportunities": sum(r["paying_switch_opportunity"] for r in rows),
            "captured": sum(r["captured_paying_switch"] for r in rows),
            "mean_incremental_ms": 1000 * stats.mean(r["incremental_vs_incumbent_s"] for r in rows),
            "mean_probe_ms": 1000 * stats.mean(r["probe_s"] for r in rows),
        }
    summary["overall"] = {
        "scenarios": len(audit),
        "paying_opportunities": sum(r["paying_switch_opportunity"] for r in audit),
        "captured": sum(r["captured_paying_switch"] for r in audit),
        "mean_incremental_ms": 1000 * stats.mean(r["incremental_vs_incumbent_s"] for r in audit),
        "mean_probe_ms": 1000 * stats.mean(r["probe_s"] for r in audit),
        "probe_samples": sum(len(r["samples"]) for r in probes.values()),
        "confirmation_samples": len(confirmations) * 2 * FULL,
    }
    _write_json(out / "summary.json", summary)
    print("Frontier audit complete; rows are correlated across reuse horizons.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arch", default="sm_120")
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    run(args.output, args.arch, tuple(args.sizes), tuple(args.seeds))
