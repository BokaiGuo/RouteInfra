#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Independently scheduled process ingress for paced Graph experiments."""

import argparse
from functools import partial
import gzip
import hashlib
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
from time import perf_counter_ns, sleep

import run_cuda_graph_cpu_layout as layout
import run_cuda_graph_recapture as experiment
import run_cuda_graph_paced_residency as paced


FAMILIES = ((176, 248), (320, 368), (448, 528))
INTERVAL_NS = round(paced.INTERVAL_S * 1e9)
STAMP = struct.Struct("!Q")
STRESS_SLOTS = (100, 600, 1100, 1600, 2100)
STALL_NS = 30_000_000
SEND_LIMIT_NS = 2_000_000


def produce(fd, count, cpu):
    paced.pin_thread(cpu)
    with socket.socket(fileno=fd) as channel:
        channel.settimeout(1)
        epoch = perf_counter_ns() + 20_000_000
        channel.sendall(STAMP.pack(epoch))
        max_send = 0
        for slot in range(count):
            due = epoch + slot * INTERVAL_NS
            delay = due - perf_counter_ns()
            if delay > 0:
                sleep(delay / 1e9)
            stamp = perf_counter_ns()
            channel.sendall(STAMP.pack(stamp))
            max_send = max(max_send, perf_counter_ns() - stamp)
        channel.sendall(STAMP.pack(max_send))


def receive(stream):
    data = stream.read(STAMP.size)
    if len(data) != STAMP.size:
        raise RuntimeError("missing ingress timestamp")
    return STAMP.unpack(data)[0]


def process_paced(values, execute, *, cpu, affinity=None):
    if affinity is not None:
        raise ValueError("process ingress owns producer placement")
    parent, child = socket.socketpair()
    with parent, child:
        parent.settimeout(5)
        child.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 524288)
        with subprocess.Popen(
            [sys.executable, __file__, "--producer", str(child.fileno()), str(len(values)), str(cpu)],
            pass_fds=(child.fileno(),),
        ) as proc:
            child.close()
            try:
                with parent.makefile("rb") as io:
                    epoch = receive(io)
                    rows = []
                    for slot, shape in enumerate(values):
                        sent = receive(io)
                        start = perf_counter_ns()
                        path, fixture = execute(slot, shape)
                        end = perf_counter_ns()
                        due = epoch + slot * INTERVAL_NS
                        if not due <= sent <= start <= end:
                            raise RuntimeError("non-monotonic ingress timing")
                        rows.append((shape, path, (sent-due)/1e9, (start-sent)/1e9,
                                     (end-start)/1e9, (end-due)/1e9, fixture))
                    max_send = receive(io)
                    if proc.wait(timeout=5) or max_send > SEND_LIMIT_NS:
                        raise RuntimeError(f"invalid ingress producer: max send {max_send} ns")
                return rows
            finally:
                if proc.poll() is None:
                    proc.kill()


def stress(cpu):
    def execute(slot, shape):
        if slot in STRESS_SLOTS:
            stop = perf_counter_ns() + STALL_NS
            while perf_counter_ns() < stop:
                continue
        return "stress", 0

    rows = process_paced((1,) * 2600, execute, cpu=cpu)
    backlog = [max(r[3] for r in rows[s+1:s+100]) for s in STRESS_SLOTS]
    late = [paced.p99([r[2] for r in rows[s:s+180]]) for s in STRESS_SLOTS]
    p99 = paced.p99([r[2] for r in rows])
    return {"submit_p99_s": p99, "per_stall_submit_p99_s": late, "post_stall_wait_s": backlog,
            "passes": max(p99, *late) <= paced.MAX_P99_SUBMIT_LAG_S and min(backlog) >= .020}


def report(out):
    cpu = layout.cpu_layout(os.sched_getaffinity(0))[1]
    out.mkdir(parents=True)
    write = paced.shared._write_json
    write(out / "protocol.json", {
        "families": FAMILIES, "producer_cpu": cpu, "interval_ns": INTERVAL_NS,
        "bursts": experiment.BURSTS, "per_burst": experiment.PER_BURST,
        "sham_s": experiment.SHAM_S, "effect_s": experiment.EFFECT_S,
        "arrival_slo_s": paced.SLO_S, "submit_lag_s": paced.MAX_P99_SUBMIT_LAG_S,
        "memory_bytes": paced.EXTRA_MEMORY, "max_send_ns": SEND_LIMIT_NS,
        "stress_slots": STRESS_SLOTS, "stress_stall_ns": STALL_NS,
        "advance": "at least two stable reversals after independent negative controls",
        "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (
            Path(__file__), Path(experiment.__file__), Path(paced.__file__),
            Path(experiment.balanced.__file__), Path(layout.__file__), Path(paced.shared.__file__))}})
    trial = stress(cpu)
    write(out / "stress.json", trial)
    print(f"Ingress stress: {trial}", flush=True)

    def collect(family, phase):
        try:
            proc = subprocess.run(
                [sys.executable, __file__, "--worker", str(family), phase, str(cpu)],
                capture_output=True, check=True, text=True, timeout=150)
            row = json.loads(proc.stdout)
            row["stderr"] = proc.stderr[-2000:]
        except (ValueError, subprocess.SubprocessError) as exc:
            row = {"error": str(exc), "stderr": (getattr(exc, "stderr", None) or "")[-4000:]}
        with gzip.open(out / f"{phase}-{family}.json.gz", "wt", encoding="utf-8") as stream:
            json.dump(row, stream, separators=(",", ":"))
        print(f"{phase} {family}: {row.get('error', 'complete')}", flush=True)
        cells = row.get("cells", [])
        return {**{k: v for k, v in row.items() if k != "cells"},
                "requests": sum(len(c["rows"]) for c in cells),
                "checks": sum(c["correctness_checks"] for c in cells),
                "windows": [{k: c[k] for k in ("pattern", "arm", "p99_from_due_s",
                                               "p99_submit_lag_s", "additional_allocated_bytes")}
                            for c in cells]}

    families = {}
    if trial["passes"]:
        for f in range(len(FAMILIES)):
            sham = collect(f, "sham")
            blocks = sham.get("blocks", [])
            screened = len(blocks) == 2 and all(
                b["gates_pass"] and abs(b["net_s"]) <= experiment.SHAM_S for b in blocks)
            families[f] = {"sham": sham, "screen_passed": screened}
        write(out / "frozen_screen.json", families)
        for f, row in families.items():
            if row["screen_passed"]:
                row["effect"] = collect(f, "effect")
                row["labels"] = {p: experiment.label(row["effect"].get("blocks", []), p)
                                 for p in ("short", "long")}
    reversals = [f for f, r in families.items()
                 if r.get("labels") == {"short": "eager", "long": "lease"}]
    write(out / "summary.json", {"stress": trial, "families": families, "reversals": reversals,
                                 "advance": len(reversals) >= 2, "llm_calls": 0})


def measure_worker(family, phase, cpu, *, families=FAMILIES, replicate=0,
                   capture_window=0, recapture_limit=experiment.BURSTS):
    return experiment.measure(
        int(family), phase == "sham", families=families,
        pacer=partial(process_paced, cpu=int(cpu)), replicate=int(replicate),
        capture_window=capture_window, recapture_limit=recapture_limit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--producer", type=int, nargs=3)
    group.add_argument("--worker", nargs=3)
    group.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.producer:
        produce(*args.producer)
    elif args.worker:
        family, phase, cpu = args.worker
        print(json.dumps(measure_worker(family, phase, cpu), separators=(",", ":")))
    else:
        report(args.output)
