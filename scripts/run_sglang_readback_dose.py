#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Test whether repeated verified KV readbacks accumulate into workflow savings."""

import argparse
from pathlib import Path
from statistics import median
import time
from urllib.error import HTTPError
from urllib.request import urlopen

from run_sglang_cutover_cost import RESUME_SLO_MS, SLOTS, WORKFLOW_SLO_MS, dump, generate, ms, server
from run_sglang_priority_kv_mechanisms import profile_coverage, run

CALIBRATION = 1472
HOLDOUT = (1440, 1504)
DOSES = (0, 4)
ROUNDS = 4
REPEATS = 3
WAIT_NS = 160_000_000
PRIOR_FLOOR_MS = 4.834657
DOSE_WORKFLOW_SLO_MS = ROUNDS * WORKFLOW_SLO_MS


def replay(port, length, root, dose, *, rounds=ROUNDS, pressure_delay_ns=0, fixed_resume_ns=None):
    if pressure_delay_ns < 0 or (pressure_delay_ns and dose != rounds):
        raise ValueError("pressure delay requires the target prime first in every round")
    for attempt in range(21):
        try:
            with urlopen(f"http://127.0.0.1:{port}/flush_cache", timeout=10) as response:
                response.read()
            break
        except HTTPError as exc:
            if exc.code != 400 or attempt == 20:
                raise
            time.sleep(.025)
    start = time.monotonic_ns()
    phases, resumes = {}, {}
    for i in range(rounds):
        pressured = i < dose
        roles = (0, 1, 2) if pressured else (1, 2, 0)
        # Equal request multiset. Only the target's position relative to the
        # two distinct pressure prefixes changes.
        for role in roles:
            if role == 1 and pressure_delay_ns:
                time.sleep(max(0, (phases[f"{i}/0"]["completed_ns"] + pressure_delay_ns
                                   - time.monotonic_ns()) / 1e9))
            phases[f"{i}/{role}"] = generate(port, root + i*4 + role, length)
        due = max(phases[f"{i}/{r}"]["completed_ns"] for r in roles)
        if fixed_resume_ns is None:
            due = max(due, phases[f"{i}/0"]["completed_ns"] + WAIT_NS)
        else:
            fixed_due = phases[f"{i}/0"]["completed_ns"] + fixed_resume_ns
            if due > fixed_due:
                raise RuntimeError("pressure requests overran fixed resume boundary")
            due = fixed_due
        time.sleep(max(0, (due - time.monotonic_ns()) / 1e9))
        row = generate(port, root + i*4, length)
        resumes[f"{i}"] = row | {"resume_ms": ms(due, row["first_ns"]), "pressured": pressured}
    return dict(workflow_ms=ms(start, resumes[str(rounds-1)]["completed_ns"]),
                phases=phases, resumes=resumes)


def profile_collect(port, out):
    measured = {dose: replay(port, CALIBRATION, 52000, dose) for dose in DOSES}
    windows = {f"{dose}/{i}": row for dose, trial in measured.items()
               for i, row in trial["resumes"].items()}
    dump(out / "workflows.json", measured)
    dump(out / "requests.json", windows)
    return windows


def mechanism(small, large):
    return all((small[f"{d}/{i}"]["bytes"] > 0) == (i < d)
               and large[f"{d}/{i}"]["bytes"] == 0 for d in DOSES for i in range(ROUNDS))


def signature(row):
    return tuple(x["output_digest"] for group in ("phases", "resumes")
                 for _, x in sorted(row[group].items()))


def assess(phases, order):
    def differences(i, j, dose):
        return [a["workflow_ms"] - b["workflow_ms"]
                for a, b in zip(phases[i][dose], phases[j][dose], strict=True)]

    layouts = [(i, j) if order[i] == 0 else (j, i) for i, j in ((0, 1), (2, 3))]
    savings = {d: [median(differences(i, j, d)) for i, j in layouts] for d in DOSES}
    interactions = [
        median(high-low for high, low in zip(differences(i, j, 4), differences(i, j, 0), strict=True))
        for i, j in layouts]
    null = {}
    for arm in (0, 1):
        i, j = (idx for idx, a in enumerate(order) if a == arm)
        d0, d4 = (differences(i, j, d) for d in DOSES)
        null[SLOTS[arm]] = median(high-low for high, low in zip(d4, d0, strict=True))
    samples = [row for phase in phases for dose in DOSES for row in phase[dose]]
    maxima = dict(resume=max(r["resume_ms"] for row in samples for r in row["resumes"].values()),
                  workflow=max(row["workflow_ms"] for row in samples))
    return dict(savings_ms=savings, interaction_ms=interactions, same_pool_interaction_ms=null,
                parity=all(len({signature(p[d][i]) for p in phases for d in DOSES}) == 1
                           for i in range(REPEATS)),
                slo=maxima["resume"] <= RESUME_SLO_MS and maxima["workflow"] <= DOSE_WORKFLOW_SLO_MS,
                maxima_ms=maxima)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18821)
    args = parser.parse_args()
    args.model = args.model.resolve(strict=True)
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True)
    args.profile_seconds, args.ready_timeout = 35, 28
    dump(args.out_dir / "protocol.json", dict(
        calibration=CALIBRATION, holdout=HOLDOUT, doses=DOSES, rounds=ROUNDS, slots=SLOTS,
        repeats=REPEATS, profile_s=args.profile_seconds, prior_floor_ms=PRIOR_FLOOR_MS,
        slo_ms=[RESUME_SLO_MS, DOSE_WORKFLOW_SLO_MS], cache_reset="outside each workflow",
        primary="paired whole-workflow savings at dose 4 minus dose 0; both orders",
        gate="interaction above max(prior floor, all absolute same-pool interactions); parity and prior SLO"))
    profiles = []
    for slots in SLOTS:
        print(f"Profile calibration: {slots} slots", flush=True)
        out = args.out_dir / f"profile-{slots}"
        rows, copies = run(args, out, slots, dtype="bfloat16",
                           extra_args=("--attention-backend", "flashinfer"), kv_collect=profile_collect)
        dump(out / "coverage.json", profile_coverage(out / "cuda.sqlite", rows))
        profiles.append(copies)
    gate = mechanism(*profiles)
    dump(args.out_dir / "mechanism.json", {"passed": gate, "copies": dict(zip(SLOTS, profiles, strict=True))})
    if not gate:
        return
    families = []
    for f, length in enumerate(HOLDOUT):
        folder = args.out_dir / str(length)
        folder.mkdir()
        order = (0, 1, 1, 0) if f == 0 else (1, 0, 0, 1)
        phases = []
        for period, arm in enumerate(order):
            out = folder / f"{period}-{SLOTS[arm]}"
            print(f"Unprofiled holdout {length} period {period+1}/4", flush=True)
            rows = {d: [] for d in DOSES}
            with server(args, out, SLOTS[arm]):
                replay(args.port, length, 53000, 0)
                for i in range(REPEATS):
                    for dose in DOSES[::(-1 if (i + period) % 2 else 1)]:
                        rows[dose].append(replay(args.port, length, 54000 + 32*i, dose))
            dump(out / "workflows.json", rows)
            phases.append(rows)
        result = dict(length=length, **assess(phases, order))
        dump(folder / "contrasts.json", result)
        families.append(result)
    floor = max(PRIOR_FLOOR_MS, *(abs(x) for r in families for x in r["same_pool_interaction_ms"].values()))
    dump(args.out_dir / "summary.json", dict(families=families, floor_ms=floor,
         confirmed=all(r["parity"] and r["slo"] and min(r["interaction_ms"]) > floor for r in families)))


if __name__ == "__main__":
    main()
