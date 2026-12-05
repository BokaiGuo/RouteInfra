#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Audit coverage and measurement sensitivity of a frozen probe policy."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import statistics as stats

from audit_cuda_switch_support_shift import DRAWS, SEED, interval
from run_cuda_precall_screen import GAIN
from run_cuda_switch_support_shift import ARMS, LEAD, RIVAL


def paired_saving_us(samples):
    pairs = defaultdict(dict)
    for row in samples:
        pair = pairs[row["pair"]]
        key = tuple(row["config"])
        if not row["correct"] or key in pair:
            raise ValueError("incorrect output or duplicate timing in direct confirmation")
        pair[key] = row["us"]
    if not pairs or any(set(pair) != {LEAD, RIVAL} for pair in pairs.values()):
        raise ValueError("incomplete incumbent/rival timing pairs")
    return stats.median(pair[LEAD] - pair[RIVAL] for pair in pairs.values())


def grade(row, switch_surplus, probe_fee):
    switched = tuple(row["selected"]) == RIVAL
    bought = row["bought"]
    paying = switch_surplus > probe_fee
    return {
        "net_s": (switch_surplus if switched else 0.0) - (probe_fee if bought else 0.0),
        "bought": bought,
        "paying": paying,
        "captured": paying and switched and bought,
        "paying_not_bought": paying and not bought,
        "paying_wrong_pick": paying and bought and not switched,
        "unpaying_purchase": bought and not paying,
        "oracle_net_s": max(0.0, switch_surplus - probe_fee),
    }


def summarize(rows):
    summary = {
        "scenarios": len(rows),
        **{k: sum(r[k] for r in rows) for k in (
            "bought", "paying", "captured", "paying_not_bought", "paying_wrong_pick", "unpaying_purchase",
        )},
        "mean_net_ms": 1000 * stats.mean(r["net_s"] for r in rows),
    }
    if "oracle_net_s" in rows[0]:
        summary["oracle_mean_net_ms"] = 1000 * stats.mean(r["oracle_net_s"] for r in rows)
    return summary


def paired_interval(by_arm, treatment, control):
    grouped = defaultdict(list)
    for arm, sign in ((treatment, 1), (control, -1)):
        values = defaultdict(list)
        for row in by_arm[arm]:
            values[row["cohort"], row["size"]].append(row["net_s"])
        for key, samples in values.items():
            grouped[key].append(sign * stats.mean(samples) * 1000)
    strata = defaultdict(list)
    for (cohort, _size), values in grouped.items():
        if len(values) != 2:
            raise ValueError("unpaired holdout shape")
        strata[cohort].append(sum(values))
    rng = random.Random(SEED)
    draws = [stats.mean(rng.choice(values) for values in strata.values() for _ in values)
             for _ in range(DRAWS)]
    return {"paired_mean_ms": stats.mean(v for values in strata.values() for v in values),
            "stratified_shape_bootstrap95_ms": interval(draws)}


def audit(directory: Path):
    def load(name):
        return json.loads((directory / f"{name}.json").read_text())

    protocol = load("protocol")
    cohorts = {int(k): v for k, v in protocol["cohorts"].items()}
    probes = {(r["size"], r["seed"]): r["wall_s"] for r in load("probe_receipts")}
    full = {(r["size"], r["seed"], tuple(r["candidate"])): r["receipt"]
            for r in load("confirmations")}
    direct = {(r["size"], r["seed"]): paired_saving_us(r["receipt"]["samples"])
              for r in load("direct_confirmations")}
    published = load("audit")
    result = {}

    def direct_grade(row):
        size, seed = row["size"], row["seed"]
        rival = full[size, seed, RIVAL]
        lead = full[size, seed, LEAD]
        surplus = row["reuse"] * direct[size, seed] / 1e6 - (rival["wall_s"] - lead["wall_s"])
        return grade(row, surplus, probes[size, seed])

    for method in ("legacy_confirmation", "direct_pair"):
        by_arm = defaultdict(list)
        for row in published:
            size, seed = row["size"], row["seed"]
            if method == "legacy_confirmation":
                paying = row["paying_switch_opportunity"]
                values = {
                    "net_s": row["incremental_net_s"],
                    "bought": row["bought"],
                    "paying": paying,
                    "captured": row["captured"],
                    "paying_not_bought": paying and not row["bought"],
                    "paying_wrong_pick": paying and row["bought"] and not row["captured"],
                    "unpaying_purchase": row["false_purchase"],
                }
            else:
                values = direct_grade(row)
            by_arm[row["arm"]].append({**values, "cohort": cohorts[size], "size": size})
        result[method] = {
            cohort: {arm: summarize(rows) for arm in ARMS if (
                rows := [r for r in by_arm[arm] if cohort == "all" or r["cohort"] == cohort]
            )}
            for cohort in ("all", *sorted(set(cohorts.values())))
        }
        result[method]["contrasts"] = {
            arm: paired_interval(by_arm, "support_aware_ev_gate", arm)
            for arm in ARMS if arm != "support_aware_ev_gate"
        }
    base = [r for r in published if r["arm"] == "incumbent_only"]
    result["label_agreement"] = {}
    for cohort in ("all", *sorted(set(cohorts.values()))):
        counts = dict(both=0, legacy_only=0, direct_only=0, neither=0)
        for row in base:
            size, seed = row["size"], row["seed"]
            if cohort != "all" and cohorts[size] != cohort:
                continue
            key = (row["paying_switch_opportunity"], direct_grade(row)["paying"])
            counts[{(True, True): "both", (True, False): "legacy_only",
                    (False, True): "direct_only", (False, False): "neither"}[key]] += 1
        result["label_agreement"][cohort] = counts
    result["direct_only_paying_by_parent_promotion"] = {}
    for row in base:
        if row["paying_switch_opportunity"] or not direct_grade(row)["paying"]:
            continue
        size, seed = row["size"], row["seed"]
        label = "/".join(
            "pass" if full[size, seed, config]["effect"]["lower95"] > GAIN else "fail"
            for config in (LEAD, RIVAL)
        )
        key = f"{cohorts[size]}: {label} (lead/rival)"
        counts = result["direct_only_paying_by_parent_promotion"]
        counts[key] = counts.get(key, 0) + 1
    result["direct_saving_us_by_shape"] = {
        size: stats.median(direct[size, seed] for seed in protocol["seeds"])
        for size in sorted(cohorts)
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.archive), indent=2, sort_keys=True))
