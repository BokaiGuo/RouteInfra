#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prospective negative-control replication before Graph feedback experiments."""

import argparse
from functools import partial
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import run_cuda_graph_process_ingress as ingress


recapture = ingress.experiment
paced = ingress.paced
FAMILIES = ((208, 288), (336, 408), (424, 488), (464, 552))
CALIBRATION_FAMILIES = ((144, 224), (256, 352), (376, 472), (504, 576))
SUPPLEMENT_FAMILIES = ((120, 168), (304, 384), (400, 480), (512, 600))
PATTERNS = ("short", "long")
REPLICATES = (0, 1)
CAPTURE_WINDOW = 180
MIN_REVERSALS = 2


def sham_pass(run):
    blocks = run.get("blocks", [])
    return (len(blocks) == 2 and {b["pattern"] for b in blocks} == set(PATTERNS)
            and all(b["gates_pass"] and abs(b["net_s"]) <= recapture.SHAM_S for b in blocks))


def select_calibrated_limit(calibration):
    family_rows = calibration.get("families", {}).get("families", {})
    eligible = []
    support = {}
    for limit in (1, 2, 3, 5):
        qualified = []
        for family, settings in family_rows.items():
            row = settings.get(str(limit), {})
            short, long = row.get("short_net_s", []), row.get("long_net_s", [])
            if (len(short) == len(long) == 2 and row.get("short_gates_pass")
                    and row.get("long_gates_pass")
                    and sum(short) / 2 <= -recapture.EFFECT_S
                    and sum(long) / 2 >= recapture.EFFECT_S):
                qualified.append(int(family))
        support[limit] = qualified
        if len(qualified) >= 3:
            eligible.append(limit)
    selected = next((limit for limit in (3, 2, 1, 5) if limit in eligible), None)
    return eligible, support, selected


def confirm_from(out, prior):
    protocol = json.loads((prior / "protocol.json").read_text())
    expected = {
        "families": [list(pair) for pair in FAMILIES],
        "calibration_families": [list(pair) for pair in CALIBRATION_FAMILIES],
        "sham_replicates": list(REPLICATES),
        "sham_limit_s": recapture.SHAM_S,
        "effect_threshold_s": recapture.EFFECT_S,
        "p99_completion_s": paced.SLO_S,
        "p99_submit_s": paced.MAX_P99_SUBMIT_LAG_S,
        "capture_window_including_trigger": CAPTURE_WINDOW,
    }
    if any(protocol.get(key) != value for key, value in expected.items()):
        raise ValueError("prior run protocol does not match frozen holdout design")
    calibration = json.loads((prior / "calibration.json").read_text())
    eligible, support, selected = select_calibrated_limit(calibration)
    screen = json.loads((prior / "frozen_screen.json").read_text())
    stress = json.loads((prior / "stress.json").read_text())
    if not stress.get("passes"):
        raise ValueError("prior independent-ingress stress gate failed")
    cpu = protocol["producer_cpu"]
    out.mkdir(parents=True)
    write = paced.shared._write_json
    write(out / "protocol.json", {
        **expected, "producer_cpu": cpu, "selected_recapture_limit": selected,
        "calibration_source": str(prior / "calibration.json"),
        "screen_source": str(prior / "frozen_screen.json"),
        "calibration_rule": "at least three of four calibration families; both SLO gates "
        "pass; mean of ABBA/BAAB short net <= -20 ms and long net >= +20 ms",
        "holdout_rule": "both short and long labels require both orientation blocks to "
        "clear the +/-20 ms threshold; both pass completion, injection and memory gates",
        "llm_calls": 0,
    })
    write(out / "calibration.json", {"eligible_limits": eligible,
                                     "family_support": support, "selected_limit": selected,
                                     "source": str(prior / "calibration.json")})
    write(out / "stress.json", stress)
    rows = {}
    for family, data in screen.items():
        rows[family] = {k: data[k] for k in ("sham_passes", "screen_passed")}
        if data["screen_passed"] and selected is not None:
            try:
                proc = subprocess.run(
                    [sys.executable, __file__, "--worker", "holdout", family, "effect", "0",
                     str(cpu), str(selected)],
                    check=True, capture_output=True, text=True, timeout=150)
                effect = json.loads(proc.stdout)
                effect["stderr"] = proc.stderr[-2000:]
            except (subprocess.SubprocessError, ValueError) as exc:
                effect = {"error": str(exc),
                          "stderr": (getattr(exc, "stderr", None) or "")[-4000:]}
            with gzip.open(out / f"effect-{family}-limit-{selected}.json.gz",
                           "wt", encoding="utf-8") as fp:
                json.dump(effect, fp, separators=(",", ":"), allow_nan=False)
            cells = effect.pop("cells", [])
            effect["requests"] = sum(len(c["rows"]) for c in cells)
            effect["checks"] = sum(c["correctness_checks"] for c in cells)
            effect["windows"] = [{k: c[k] for k in ("pattern", "arm", "p99_from_due_s",
                                                    "p99_submit_lag_s", "additional_allocated_bytes")}
                                 for c in cells]
            rows[family]["effect"] = effect
            rows[family]["labels"] = {
                pattern: recapture.label(effect.get("blocks", []), pattern) for pattern in PATTERNS
            }
            print(f"effect {FAMILIES[int(family)]}: {rows[family]['labels']}", flush=True)
    reversals = [f for f, row in rows.items()
                 if row.get("labels") == {"short": "eager", "long": "lease"}]
    write(out / "frozen_screen.json", screen)
    write(out / "summary.json", {"calibration": {"eligible_limits": eligible,
                                                   "family_support": support,
                                                   "selected_limit": selected},
                                 "families": rows, "reversals": reversals,
                                 "advance": len(reversals) >= MIN_REVERSALS, "llm_calls": 0})


def supplement_from(out, prior):
    calibration = json.loads((prior / "calibration.json").read_text())
    selected = calibration["selected_limit"]
    if selected != 1:
        raise ValueError("supplement protocol is frozen for recapture limit 1")
    out.mkdir(parents=True)
    cpu = ingress.layout.cpu_layout(os.sched_getaffinity(0))[1]
    write = paced.shared._write_json
    write(out / "protocol.json", {
        "families": [list(pair) for pair in SUPPLEMENT_FAMILIES],
        "source_calibration": str(prior / "calibration.json"),
        "selected_recapture_limit": selected, "sham_replicates": REPLICATES,
        "producer_cpu": cpu, "sham_limit_s": recapture.SHAM_S,
        "effect_threshold_s": recapture.EFFECT_S, "completion_p99_slo_s": paced.SLO_S,
        "submit_p99_slo_s": paced.MAX_P99_SUBMIT_LAG_S,
        "capture_window": CAPTURE_WINDOW,
        "no_retuning": "limit remains 1; no threshold or shape filtering after execution",
    })
    rows = {f: {"shams": []} for f in range(len(SUPPLEMENT_FAMILIES))}

    def collect(family, phase, replica):
        proc = subprocess.run(
            [sys.executable, __file__, "--worker", "supplement", str(family), phase,
             str(replica), str(cpu), str(selected)],
            check=True, capture_output=True, text=True, timeout=150)
        raw = json.loads(proc.stdout)
        raw["stderr"] = proc.stderr[-2000:]
        with gzip.open(out / f"{phase}-{family}-{replica}-limit-{selected}.json.gz",
                       "wt", encoding="utf-8") as fp:
            json.dump(raw, fp, separators=(",", ":"), allow_nan=False)
        cells = raw.pop("cells", [])
        result = {**raw, "requests": sum(len(c["rows"]) for c in cells),
                  "checks": sum(c["correctness_checks"] for c in cells),
                  "windows": [{k: c[k] for k in ("pattern", "arm", "p99_from_due_s",
                                                 "p99_submit_lag_s", "additional_allocated_bytes")}
                              for c in cells]}
        print(f"supplement {phase} {SUPPLEMENT_FAMILIES[family]} repeat={replica}: "
              f"{sham_pass(result) if phase == 'sham' else 'complete'}", flush=True)
        return result

    for replica in REPLICATES:
        order = range(len(rows)) if replica == 0 else reversed(range(len(rows)))
        for family in order:
            rows[family]["shams"].append(collect(family, "sham", replica))
    for row in rows.values():
        row["sham_passes"] = [sham_pass(item) for item in row["shams"]]
        row["screen_passed"] = row["sham_passes"] == [True, True]
    write(out / "frozen_screen.json", rows)
    for family, row in rows.items():
        if row["screen_passed"]:
            effect = collect(family, "effect", 0)
            row["effect"] = effect
            row["labels"] = {p: recapture.label(effect.get("blocks", []), p) for p in PATTERNS}
    reversals = [f for f, row in rows.items()
                 if row.get("labels") == {"short": "eager", "long": "lease"}]
    write(out / "summary.json", {"families": rows, "reversals": reversals,
                                 "advance": len(reversals) >= MIN_REVERSALS, "llm_calls": 0})


def run(out):
    cpu = ingress.layout.cpu_layout(os.sched_getaffinity(0))[1]
    out.mkdir(parents=True)
    write = paced.shared._write_json
    scripts = (ingress, ingress.layout, recapture, recapture.balanced, paced, paced.shared)
    sources = [Path(__file__), *(Path(mod.__file__) for mod in scripts)]
    write(out / "protocol.json", {
        "families": FAMILIES, "calibration_families": CALIBRATION_FAMILIES,
        "sham_replicates": REPLICATES, "producer_cpu": cpu,
        "interval_ns": ingress.INTERVAL_NS, "bursts": recapture.BURSTS,
        "per_burst": recapture.PER_BURST, "seed": recapture.SEED,
        "sham_limit_s": recapture.SHAM_S, "effect_threshold_s": recapture.EFFECT_S,
        "p99_completion_s": paced.SLO_S, "p99_submit_s": paced.MAX_P99_SUBMIT_LAG_S,
        "additional_allocated_bytes": paced.EXTRA_MEMORY, "max_send_ns": ingress.SEND_LIMIT_NS,
        "capture_window_including_trigger": CAPTURE_WINDOW,
        "recapture_limit_calibration": [1, 2, 3, 5],
        "calibration_selection": (
            "a limit qualifies when at least three of four independent calibration families "
            "pass both SLO orientations, mean short net <= -20 ms, and mean long net >= +20 ms"
        ),
        "min_reversals": MIN_REVERSALS, "feedback_calls": 0,
        "screen": "each replicate passes both same-pattern sham blocks; no retries",
        "effect": "independent process, both orientations, short loss and long win",
        "score": "sum of synchronous service wall times, including eager fallback and inline capture",
        "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}})
    stress = ingress.stress(cpu)
    write(out / "stress.json", stress)
    print(f"CPU ingress stress: {stress}", flush=True)

    # Separate calibration shapes select the recapture cap; held-out families below
    # are never used to tune this action parameter.
    calibration = {}
    if stress["passes"]:
        try:
            proc = subprocess.run(
                [sys.executable, __file__, "--calibration-worker", str(cpu)],
                check=True, capture_output=True, text=True, timeout=900)
            calibration = json.loads(proc.stdout)
            calibration["stderr"] = proc.stderr[-2000:]
        except (subprocess.SubprocessError, ValueError) as exc:
            calibration = {"error": str(exc),
                           "stderr": (getattr(exc, "stderr", None) or "")[-4000:]}
    eligible_limits = [limit for limit in (1, 2, 3, 5)
                       if calibration.get("by_limit", {}).get(str(limit), {}).get("eligible")]
    selected_limit = next((limit for limit in (3, 2, 1, 5) if limit in eligible_limits), None)
    write(out / "calibration.json", {"families": calibration,
                                     "eligible_limits": eligible_limits,
                                     "selected_limit": selected_limit})

    def collect(family, phase, replica, limit=recapture.BURSTS):
        try:
            proc = subprocess.run(
                [sys.executable, __file__, "--worker", "holdout", str(family), phase, str(replica),
                 str(cpu), str(limit)],
                check=True, capture_output=True, text=True, timeout=150)
            payload = json.loads(proc.stdout)
            payload["stderr"] = proc.stderr[-2000:]
        except (subprocess.SubprocessError, ValueError) as exc:
            payload = {"error": str(exc), "stderr": (getattr(exc, "stderr", None) or "")[-4000:]}
        with gzip.open(out / f"{phase}-{family}-{replica}-limit-{limit}.json.gz",
                       "wt", encoding="utf-8") as fp:
            json.dump(payload, fp, separators=(",", ":"), allow_nan=False)
        cells = payload.pop("cells", [])
        result = {**payload, "requests": sum(len(c["rows"]) for c in cells),
                  "checks": sum(c["correctness_checks"] for c in cells),
                  "windows": [{k: c[k] for k in ("pattern", "arm", "p99_from_due_s",
                                                 "p99_submit_lag_s", "additional_allocated_bytes")}
                              for c in cells]}
        marker = sham_pass(result) if phase == "sham" else {
            p: recapture.label(result.get("blocks", []), p) for p in PATTERNS}
        print(f"{phase} {FAMILIES[family]} repeat={replica}: {result.get('error', marker)}",
              flush=True)
        return result

    rows = {f: {"shams": []} for f in range(len(FAMILIES))}
    if stress["passes"]:
        # Round-robin independent shams; reverse the family order in round two.
        for replica in REPLICATES:
            for f in (rows if replica == 0 else reversed(rows)):
                rows[f]["shams"].append(collect(f, "sham", replica))
    for row in rows.values():
        row["sham_passes"] = [sham_pass(s) for s in row["shams"]]
        row["screen_passed"] = row["sham_passes"] == [True, True]
    write(out / "frozen_screen.json", rows)
    for f, row in rows.items():
        if row["screen_passed"] and selected_limit is not None:
            row["effect"] = effect = collect(f, "effect", 0, selected_limit)
            row["labels"] = {p: recapture.label(effect.get("blocks", []), p) for p in PATTERNS}
    reversals = [f for f, r in rows.items()
                 if r.get("labels") == {"short": "eager", "long": "lease"}]
    write(out / "summary.json", {"stress": stress, "calibration": {
        "eligible_limits": eligible_limits, "selected_limit": selected_limit},
        "families": rows, "reversals": reversals,
        "advance": len(reversals) >= MIN_REVERSALS, "llm_calls": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--worker", nargs=6)
    group.add_argument("--calibration-worker", type=int)
    parser.add_argument("--confirm-from", type=Path)
    parser.add_argument("--supplement-from", type=Path)
    group.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.worker:
        family_set, family, phase, replica, cpu, limit = args.worker
        families = SUPPLEMENT_FAMILIES if family_set == "supplement" else FAMILIES
        print(json.dumps(ingress.measure_worker(
            family, phase, cpu, families=families, replicate=int(replica),
            capture_window=CAPTURE_WINDOW, recapture_limit=int(limit)),
            separators=(",", ":"), allow_nan=False))
    elif args.calibration_worker is not None:
        cpu = args.calibration_worker
        outcome = {}
        for family, shapes in enumerate(CALIBRATION_FAMILIES):
            outcome[family] = {}
            for limit in (1, 2, 3, 5):
                row = ingress.measure_worker(
                    family, "effect", cpu, families=CALIBRATION_FAMILIES,
                    capture_window=CAPTURE_WINDOW, recapture_limit=limit)
                short = [b for b in row["blocks"] if b["pattern"] == "short"]
                long = [b for b in row["blocks"] if b["pattern"] == "long"]
                outcome[family][str(limit)] = {
                    "short_net_s": [b["net_s"] for b in short],
                    "long_net_s": [b["net_s"] for b in long],
                    "short_gates_pass": all(b["gates_pass"] for b in short),
                    "long_gates_pass": all(b["gates_pass"] for b in long),
                }
            print(f"calibrated family {shapes}", file=sys.stderr, flush=True)
        by_limit = {}
        for limit in (1, 2, 3, 5):
            rows = [outcome[f][str(limit)] for f in outcome]
            qualified = [f for f, r in enumerate(rows)
                         if r["short_gates_pass"] and r["long_gates_pass"]
                         and sum(r["short_net_s"]) / len(r["short_net_s"])
                         <= -recapture.EFFECT_S
                         and sum(r["long_net_s"]) / len(r["long_net_s"])
                         >= recapture.EFFECT_S]
            by_limit[str(limit)] = {
                "qualifying_families": qualified,
                "qualifying_count": len(qualified),
                "eligible": len(qualified) >= 3,
            }
        print(json.dumps({"families": outcome, "by_limit": by_limit},
                         separators=(",", ":"), allow_nan=False))
    elif args.confirm_from is not None:
        if args.output is None:
            parser.error("--confirm-from requires --output")
        confirm_from(args.output, args.confirm_from)
    elif args.supplement_from is not None:
        if args.output is None:
            parser.error("--supplement-from requires --output")
        supplement_from(args.output, args.supplement_from)
    else:
        run(args.output)
