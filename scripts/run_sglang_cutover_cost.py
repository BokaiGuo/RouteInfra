#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Measure an isolated single-GPU drain-and-restart SGLang cutover."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from threading import Event
import math
import os
import signal
import subprocess
import sys
import time

from run_sglang_priority_kv_mechanisms import LAUNCH, dump, generate

SLOTS = (4096, 8192)
LENGTHS = (1568, 1696, 1856)
REPEATS = 4
WAIT = .160
HORIZONS = (8, 256)
RESUME_SLO_MS = 100
WORKFLOW_SLO_MS = 1000


def ms(start, end):
    return (end - start) / 1e6


@contextmanager
def server(args, directory, slots):
    directory.mkdir()
    command = [sys.executable, "-c", LAUNCH, "--model-path", str(args.model), "--host", "127.0.0.1",
               "--port", str(args.port), "--disable-cuda-graph", "--context-length", "4096",
               "--max-total-tokens", str(slots), "--max-running-requests", "16",
               "--chunked-prefill-size", "2048", "--dtype", "bfloat16", "--mem-fraction-static", ".75",
               "--random-seed", "20261206", "--page-size", "16", "--enable-hierarchical-cache",
               "--hicache-size", "2", "--hicache-io-backend", "direct",
               "--hicache-write-policy", "write_through", "--attention-backend", "flashinfer"]
    dump(directory / "command.json", command)
    log_path = directory / "server.log"
    with log_path.open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                   env=os.environ | {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
        try:
            deadline = time.monotonic() + 35
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"server exited: {log_path}")
                if "server is fired up" in log_path.read_text(errors="replace"):
                    break
                time.sleep(.025)
            else:
                raise TimeoutError(f"server not ready: {log_path}")
            yield process
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)


def workflow(port, root, length):
    started = time.monotonic_ns()
    phases = [generate(port, root + offset, length) for offset in (0, 1, 2)]
    # Fixed workflow time origin: the continuation cannot run until both the
    # tool wait and the two ordered cache-pressure phases have completed.
    due = phases[0]["completed_ns"] + round(WAIT * 1e9)
    time.sleep(max(0, (due - time.monotonic_ns()) / 1e9))
    resume = generate(port, root, length)
    return {"workflow_ms": ms(started, resume["completed_ns"]),
            "resume_ms": ms(due, resume["first_ns"]), "phases": [*phases, resume]}


def measure(port, block):
    # One unscored family-specific warm-up, identically applied to both arms.
    root = 44000 + block * 128
    workflow(port, root, LENGTHS[block])
    return [workflow(port, root + 4 * (i + 1), LENGTHS[block]) for i in range(REPEATS)]


def drain(port, block):
    event = Event()
    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(generate, port, 45000 + block, 128, 64, None, event)
        if not event.wait(10):
            raise RuntimeError("drain sentinel never started")
        closed = time.monotonic_ns()
        # The harness is the sole client. After this boundary it submits
        # nothing until the new process is ready for a validation canary.
        row = job.result()
        if not row["first_ns"] <= closed < row["last_ns"]:
            raise RuntimeError("cutover did not drain an actively decoding request")
    return closed, time.monotonic_ns(), row


def audit(before, after, cutover):
    pairs = list(zip(before, after, strict=True))
    parity = all([r["output_digest"] for r in a["phases"]] ==
                 [r["output_digest"] for r in b["phases"]] for a, b in pairs)
    slo = all(r["resume_ms"] <= RESUME_SLO_MS and r["workflow_ms"] <= WORKFLOW_SLO_MS
              for a, b in pairs for r in (a, b))
    cost = cutover["total_ms"]
    deltas = [a["workflow_ms"] - b["workflow_ms"] for a, b in pairs]
    gain = median(deltas)
    return {"parity": parity, "steady_slo": slo, "workflow_savings_ms": deltas,
            "resume_savings_ms": [a["resume_ms"] - b["resume_ms"] for a, b in pairs],
            "net_ms": {n: n * gain - cost for n in HORIZONS} if parity and slo else None,
            "point_break_even_workflows": math.ceil(cost / gain) if parity and slo and gain > 0 else None}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--port", type=int, default=18821)
    args = p.parse_args()
    args.model = args.model.resolve(strict=True)
    args.out_dir.mkdir(parents=True)
    dump(args.out_dir / "protocol.json", dict(slots=SLOTS, lengths=LENGTHS, waits_s=WAIT,
         repeats=REPEATS, horizons=HORIZONS, resume_slo_ms=RESUME_SLO_MS,
         workflow_slo_ms=WORKFLOW_SLO_MS, mode="paused ingress, single replica",
         ordering="4096 incumbent then restart to 8192; not counterbalanced"))
    finished = []
    for block, length in enumerate(LENGTHS):
        print(f"Family {length}: steady incumbent, drain, process replacement, verify, steady candidate",
              flush=True)
        folder = args.out_dir / str(length)
        folder.mkdir()
        with server(args, folder / "incumbent", SLOTS[0]):
            reference = generate(args.port, 47000 + block, 256, 4)
            before = measure(args.port, block)
            closed, drained, sentinel = drain(args.port, block)
        stopped = time.monotonic_ns()
        with server(args, folder / "replacement", SLOTS[1]):
            ready = time.monotonic_ns()
            canary = generate(args.port, 47000 + block, 256, 4)
            verified = time.monotonic_ns()
            timeline = dict(drain_ms=ms(closed, drained), stop_ms=ms(drained, stopped),
                            replace_ready_ms=ms(stopped, ready), verify_ms=ms(ready, verified),
                            total_ms=ms(closed, verified))
            dump(folder / "cutover.json", dict(timeline=timeline, drained_request=sentinel,
                 reference=reference, canary=canary))
            if reference["output_digest"] != canary["output_digest"]:
                raise RuntimeError("cutover canary token parity failed; admission stays closed")
            after = measure(args.port, block)
        dump(folder / "workflows.json", dict(incumbent=before, replacement=after))
        finished.append(dict(length=length, cutover=timeline, **audit(before, after, timeline)))
        dump(args.out_dir / "summary.json", finished)


if __name__ == "__main__":
    main()
