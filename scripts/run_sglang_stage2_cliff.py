#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Look for persistent cache degradation after withdrawing an admission cap."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
import time

from routeinfra.research.serving_forks import digest
from routeinfra.research.token_serving_replay import Branch, CliffGate, Window, assess_cliff
from run_sglang_cutover_cost import dump, generate, server

MENU = (("quiet", "hold"), ("burst", "hold"), ("burst", "drain"), ("burst", "admission"))
PREFIXES = (44000, 44001, 44002)
REQUESTS = 32
INTERVAL_S = .04
WINDOW_S = .32
BINS = 4


def collect(port, length, history, arm, out):
    golden = {token: generate(port, token, length)["output_digest"] for token in PREFIXES}
    burst_count = 24 if history == "burst" else 0
    # Admit the same burst multiset. Admission paces its ingress; it is not a
    # scheduling flag and does not change the common post-frontier traffic.
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=2 if arm == "admission" else 24) as pool:
        request = lambda i: generate(port, 46000 + i, length)
        if arm == "drain":
            bursts = list(pool.map(request, range(burst_count // 2)))
            time.sleep(.25)
            bursts.extend(pool.map(request, range(burst_count // 2, burst_count)))
        else:
            bursts = list(pool.map(request, range(burst_count)))
    elapsed = time.monotonic() - start
    # Take all branches to the same offset after burst launch. If a branch
    # cannot finish within it, do not compare against a shifted frontier.
    frontier = start + 8
    if time.monotonic() > frontier:
        raise TimeoutError("burst did not drain before frozen frontier")
    arrivals = tuple(i * INTERVAL_S for i in range(REQUESTS))

    def submit(i):
        due = frontier + arrivals[i]
        time.sleep(max(0, due - time.monotonic()))
        token = PREFIXES[i % len(PREFIXES)]
        row = generate(port, token, length)
        return row | {"planned_s": due, "looked_up": True,
                      "valid": row["output_digest"] == golden[token]}

    with ThreadPoolExecutor(max_workers=REQUESTS) as pool:
        rows = list(pool.map(submit, range(REQUESTS)))
    dump(out / "requests.json", {"burst": bursts, "common": rows})
    if any(not -0.001 <= r["submitted_ns"] / 1e9 - r["planned_s"] <= .005 for r in rows):
        raise ValueError("common arrivals missed the frozen timeline")

    windows = []
    for i in range(BINS):
        lo, hi = frontier + i * WINDOW_S, frontier + (i + 1) * WINDOW_S
        offered = [r for r in rows if i == min(BINS - 1, round((r["planned_s"] - frontier) / INTERVAL_S) // 8)]
        done = [r for r in rows if lo <= r["completed_ns"] / 1e9 < hi]
        windows.append(Window(len(offered), len(done), 0,
                              sum(r["cached_tokens"] < length - 16 for r in offered),
                              len(offered), all(r["valid"] for r in offered)))
    return (Branch("post-burst+8s", digest(str((PREFIXES, length, arrivals))), tuple(windows), elapsed),
            golden)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18842)
    args = parser.parse_args()
    args.model = args.model.resolve(strict=True)
    out = args.out_dir.resolve()
    out.mkdir(parents=True)
    gate = CliffGate(2, 1, .25, 0, .10)
    dump(out / "protocol.json", {"gate": asdict(gate), "lengths": [1472, 1552], "menu": MENU,
                                 "family_order": ["forward", "reverse"], "requests": REQUESTS,
                                 "interval_s": INTERVAL_S, "window_s": WINDOW_S,
                                 "intervention": "temporary ingress concurrency cap (no reset)"})
    results = {}
    for j, length in enumerate((1472, 1552)):
        branches, outputs, errors = {}, [], []
        for history, arm in MENU if j == 0 else reversed(MENU):
            directory = out / f"{length}-{history}-{arm}"
            print(directory.name, flush=True)
            try:
                with server(args, directory, 4096):
                    branch, golden = collect(args.port, length, history, arm, directory)
                branches[history, arm] = branch
                outputs.append(golden)
            except Exception as exc:
                errors.append(f"{history}/{arm}: {type(exc).__name__}: {exc}")
        qualified = not errors and all(g == outputs[0] for g in outputs)
        results[length] = {"gate": assess_cliff(branches, gate) if qualified else None,
                           "branches": {"/".join(k): asdict(v) for k, v in branches.items()},
                           "errors": errors, "baseline_token_parity": qualified}
        dump(out / "summary.json", results)


if __name__ == "__main__":
    main()
