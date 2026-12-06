#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Collect the complete A/B intervention matrix on independent SGLang processes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from threading import Event
import time
from urllib.request import urlopen

from routeinfra.research.serving_crossover import Cell, Gate, KEEP, KV, MENU, SCHEDULE, assess_crossover
from routeinfra.research.serving_forks import digest
from run_sglang_same_resume_match import A_FLAGS
from run_sglang_symptom_match import at, attach, dump, generate, run

FAMILIES = {"calibration": (1536, 1760), "holdout": (1520, 1776)}
PRIORITY = 10


def workflow(port, *, state, action, length, root, rid, short_decode):
    with urlopen(f"http://127.0.0.1:{port}/flush_cache", timeout=10) as response:
        response.read()
    start = time.monotonic_ns()
    prime = generate(port, root, length)
    priority = PRIORITY if action == SCHEDULE else 0
    if state == "A":
        with ThreadPoolExecutor(3) as pool:
            events = (Event(), Event())
            running = [pool.submit(generate, port, root + i + 1, 192, n, 0, events[i])
                       for i, n in enumerate((short_decode, 54))]
            if not all(e.wait(10) for e in events):
                raise RuntimeError("active decode barrier timed out")
            due = time.monotonic_ns() + 160_000_000
            time.sleep(.145)
            contender = pool.submit(generate, port, root + 3, 16, 1, 0)
            resume = at(port, root, length, due, rid, priority)
            controls = [contender.result(), *(x.result() for x in running)]
        admission = (controls[0]["submitted_ns"] < resume["submitted_ns"] < controls[0]["first_ns"]
                     and all(x["first_ns"] < resume["submitted_ns"] < x["last_ns"] for x in controls[1:])
                     and (controls[0]["first_ns"] > resume["first_ns"]) == (action == SCHEDULE))
    else:
        controls = [generate(port, root + i, length) for i in (1, 2)]
        due = max(prime["completed_ns"] + 160_000_000, controls[-1]["completed_ns"])
        resume = at(port, root, length, due, rid, priority)
        admission = False
    return resume | {"admission": admission,
                     "parent": {
                         "prime_cached_tokens": prime["cached_tokens"],
                         "contender_queued_while_both_decoding": (
                             controls[0]["submitted_ns"] < resume["submitted_ns"] < controls[0]["first_ns"]
                             and all(x["first_ns"] < resume["submitted_ns"] < x["last_ns"]
                                     for x in controls[1:])
                         ) if state == "A" else None,
                         "evictor_cached_tokens": [x["cached_tokens"] for x in controls]
                         if state == "B" else None,
                     },
                     "workflow_ms": (max(x["completed_ns"] for x in [resume, *controls]) - start) / 1e6,
                     "correct": prime["output_digest"] == resume["output_digest"],
                     "cohort": digest(str([x["output_digest"] for x in [prime, resume, *controls]]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--split", choices=FAMILIES, default="calibration")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--port", type=int, default=18841)
    parser.add_argument("--ready-timeout", type=float, default=45)
    parser.add_argument("--profile-seconds", type=int, default=22)
    args = parser.parse_args()
    out = args.out_dir.resolve()
    gate = Gate()
    # Each order position is a distinct process. Actions cycle through positions.
    orders = tuple(MENU[i:] + MENU[:i] for i in range(len(MENU)))
    lengths = FAMILIES[args.split]
    names = tuple(map(str, lengths))
    args.model = args.model.resolve(strict=True)
    if args.split == "holdout":
        import json

        if args.calibration is None:
            parser.error("holdout requires the frozen calibration summary")
        audit = json.loads(args.calibration.read_text())
        if (audit.get("split") != "calibration" or not audit.get("eligible")
                or audit.get("gate") != asdict(gate) or audit.get("model") != str(args.model)):
            parser.error("calibration did not pass with the same gate and model")
    out.mkdir(parents=True)
    dump(out / "protocol.json", {"split": args.split, "families": lengths, "model": str(args.model),
                                "gate": asdict(gate), "orders": orders, "short_decode": 22,
                                "profile_duration_s": args.profile_seconds,
                                "economics": "paired steady replay; pool cutover not included"})
    cells, failures = [], []
    for profile in (False, True):
        for trial, order in enumerate(orders):
            for position, action in enumerate(order):
                slots = 8192 if action == KV else 4096
                name = f"{'profile' if profile else 'plain'}-{trial}-{action}"
                print(name, flush=True)

                def collect(port, directory):
                    rows = {}
                    for i, length in enumerate(lengths):
                        for state in (("A", "B") if trial % 2 == 0 else ("B", "A")):
                            root = 41000 + trial * 32 + i * 8
                            rid = f"{state}-{length}"
                            rows[rid] = workflow(port, state=state, action=action, length=length,
                                                 root=root, rid=rid, short_decode=22)
                            dump(directory / "requests.json", rows)
                    return rows

                try:
                    rows, _ = run(args, out / name, slots, extra_args=A_FLAGS, dtype="bfloat16",
                                  kv_collect=collect, profile_kv=profile)
                    if profile:
                        rows = attach(out / name, rows)
                        dump(out / name / "diagnostics.json", {
                            key: {metric: row[metric] for metric in (
                                "release_ms", "queue_ms", "h2d_bytes", "h2d_copy_ms_sum", "kernels",
                            )} for key, row in rows.items()
                        })
                    batch = [Cell(
                        family=str(length), state=state, action=action, trial=trial, order=position,
                        request_digest=digest(str((41000 + trial * 32 + i * 8, length, 1))),
                        output_digest=row["output_digest"], cohort_digest=row["cohort"],
                        resume_ms=row["release_ms"], workflow_ms=row["workflow_ms"],
                        profile=profile, queue_ms=row.get("queue_ms"), h2d_bytes=row.get("h2d_bytes"),
                        kernels=row.get("kernels"), correct=row["correct"], admission=row["admission"],
                        submission_lag_ms=row["lag_ms"],
                    ) for i, length in enumerate(lengths) for state in ("A", "B")
                        for row in (rows[f"{state}-{length}"],)]
                    cells.extend(batch)
                except Exception as exc:
                    failures.append({"process": name, "error": f"{type(exc).__name__}: {exc}"})
                    dump(out / "failures.json", failures)
                    if len(failures) == 3 and not cells:
                        break
                dump(out / "cells.json", [asdict(c) for c in cells])
            if len(failures) == 3 and not cells:
                break
        if len(failures) == 3 and not cells:
            break
    result = assess_crossover(cells, families=names, gate=gate)
    dump(out / "summary.json", result | {"split": args.split, "gate": asdict(gate), "failures": failures,
                                       "model": str(args.model), "scored_cells": len(cells)})


if __name__ == "__main__":
    main()
