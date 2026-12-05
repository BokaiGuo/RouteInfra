#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Matched CUDA probe wall-cost benchmark and prospective break-even replay."""
from __future__ import annotations

import argparse
import json
import math
import random
import select
import statistics
import subprocess
import time
from pathlib import Path

from run_cuda_feedback_presentation import (
    MODEL, ROOT, _ollama_model_digest, _run_binary, _write_json, sha256_file,
)
from run_cuda_probe_deploy import TASKS, evaluator, qualifies, query

MODES = ("spawn", "resident", "resident_cold")
HORIZONS = (10_000, 100_000, 1_000_000)
CALIBRATION = (1013, 1429)
HOLDOUT = (1139, 1567)
STATES = {"unpadded": (2, 32), "padded16": (3, 16)}


def decide(reuse: int, saving_us: float, cost_s: float) -> dict:
    """Approve only strictly positive projected net savings."""
    if (type(reuse) is not int or reuse < 0 or not math.isfinite(saving_us)
            or not math.isfinite(cost_s) or cost_s < 0):
        raise ValueError("invalid break-even inputs")
    cost_us = cost_s * 1e6
    return {
        "probe": saving_us > 0 and reuse * saving_us > cost_us,
        "saving_us_per_use": saving_us, "cost_s": cost_s,
        "required_reuses": math.floor(cost_us / saving_us) + 1 if saving_us > 0 else None,
    }


class Resident:
    def __init__(self, binary: Path):
        self.binary = binary

    def __enter__(self):
        start = time.perf_counter()
        self.worker = subprocess.Popen(
            [str(self.binary), "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            bufsize=0,
        )
        try:
            if self.read() != {"ready": True}:
                raise ValueError("missing resident readiness")
        except BaseException:
            self.worker.kill()
            self.worker.communicate()
            raise
        self.startup_s = time.perf_counter() - start
        return self

    def read(self) -> dict:
        # Unbuffered pipe avoids hiding pending bytes from select. The protocol
        # permits one short response line per request.
        stream = self.worker.stdout
        deadline = time.monotonic() + 30
        line = bytearray()
        while len(line) < 4096:
            if not select.select([stream], [], [], max(0, deadline - time.monotonic()))[0]:
                raise TimeoutError("resident CUDA worker did not reply")
            byte = stream.read(1)
            if not byte:
                raise RuntimeError("resident CUDA worker closed stdout")
            if byte == b"\n":
                return json.loads(line)
            line.extend(byte)
        raise ValueError("oversize resident reply")

    def sample(self, config: tuple, n: int) -> float:
        request = f"{config[0]} {config[1]} {n}\n".encode()
        if self.worker.stdin.write(request) != len(request):
            raise OSError("short CUDA worker request")
        row = self.read()
        if row.get("status") != "pass" or row.get("n") != n:
            raise ValueError("invalid CUDA worker receipt")
        return float(row["time_us"])

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is not None:
            self.worker.kill()
        self.worker.stdin.close()
        try:
            rc = self.worker.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.worker.kill()
            self.worker.wait()
            raise
        finally:
            self.worker.stdout.close()
        if rc and exc_type is None:
            raise RuntimeError(f"resident CUDA worker exited {rc}")


def campaign(run_sample, parent, probe, size, pairs, seed) -> dict:
    rng = random.Random(seed)
    rows = []
    start = time.perf_counter()
    for pair in range(pairs):
        configs = [parent, probe]
        rng.shuffle(configs)
        for config in configs:
            elapsed = run_sample(config, size)
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise ValueError("invalid CUDA timing")
            rows.append({"size": size, "pair": pair, "config": config, "us": elapsed, "correct": True})
    return {"wall_s": time.perf_counter() - start, "samples": rows}


def matched(binary, parent, probe, size, pairs, seed, order) -> dict:
    result = {}
    for mode in order:
        if mode == "spawn":
            result[mode] = campaign(lambda c, n: _run_binary(binary, c, n),
                                    parent, probe, size, pairs, seed)
        else:
            start = time.perf_counter()
            with Resident(binary) as worker:
                result[mode] = campaign(worker.sample, parent, probe, size, pairs, seed)
                result[mode]["startup_s"] = worker.startup_s
            result[mode]["cold_wall_s"] = time.perf_counter() - start
        result[mode]["effect"] = evaluator(
            result[mode]["samples"], (size,), seed,
        )(parent, probe)[0]
    return result


def wall(row, mode):
    return row["resident"]["cold_wall_s"] if mode == "resident_cold" else row[mode]["wall_s"]


def saving(effect, *, conservative):
    if conservative:
        # A plug-in estimate, not a joint lower confidence limit on absolute
        # savings: ratio bound and incumbent sample median are separate.
        return effect["parent_median_us"] * (1 - 1 / effect["lower95"])
    return effect["parent_median_us"] - effect["probe_median_us"]


def run(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = ROOT / "examples/performance_evolution/transpose_probe.cu"
    binary = out / "transpose"
    cmd = ["nvcc", "-O3", f"-arch={args.arch}", str(source), "-o", str(binary)]
    subprocess.run(cmd, check=True, timeout=90)
    menu = TASKS["transpose"]["menu"]
    _write_json(out / "protocol.json", {
        "schema": "routeinfra.cuda-resident-probe.v1",
        "source_sha256": sha256_file(source), "binary_sha256": sha256_file(binary),
        "runner_sha256": sha256_file(Path(__file__)),
        "model": args.model, "model_digest": _ollama_model_digest(args.model), "compile": cmd,
        "gpu": subprocess.check_output([
            "nvidia-smi", "--query-gpu=name,driver_version,pci.bus_id", "--format=csv,noheader",
        ], text=True).strip(), "states": STATES, "calibration": CALIBRATION, "holdout": HOLDOUT,
        "horizons": HORIZONS, "pairs": args.pairs, "seed": args.seed,
        "policy": "shared minimum calibration saving across sizes and modes; all ratio bounds must pass promotion; mode-specific maximum calibration wall; strict positive net",
        "oracle": "same selected candidate, promote on each held-size lower95 speedup > 1.02",
        "cost_scope": "marginal probe wall; also report model+probe break-even, excluding prior collection",
        "holdout_policy": "frozen decisions before holdout; audit probes executed even after a stop",
        "proposal_policy": "fixed padded-32 control, no LLM" if args.fixed_control else "one LLM proposal per state",
    })
    proposals, calibration, decisions, holdout, audit = {}, {}, [], {}, []
    for index, (state, parent) in enumerate(STATES.items()):
        if args.fixed_control:
            proposals[state] = {"call": None, "wall_s": 0.0, "selected": (3, 32)}
            continue
        options = {f"{c[0]}-{c[1]}": c for c in menu if c != parent}
        start = time.perf_counter()
        call = query(args.model, "probe", {
            "task": TASKS["transpose"]["description"], "incumbent": menu[parent],
            "menu": {k: menu[c] for k, c in options.items()},
        }, args.seed + index)
        proposals[state] = {"call": call, "wall_s": time.perf_counter() - start,
                            "selected": options.get(call["response"])}
    _write_json(out / "proposals.json", proposals)
    for index, (state, parent) in enumerate(STATES.items()):
        probe = proposals[state]["selected"]
        calibration[state] = []
        for k, size in enumerate(CALIBRATION):
            if probe is not None:
                order = ("spawn", "resident") if (index + k) % 2 == 0 else ("resident", "spawn")
                calibration[state].append(matched(
                    binary, parent, probe, size, args.pairs, args.seed + index * 10 + k, order,
                ))
        rows = calibration[state]
        effects = [r[timer]["effect"] for r in rows for timer in ("spawn", "resident")]
        gain = min(saving(e, conservative=True) for e in effects) if qualifies(effects) else 0
        for mode in MODES:
            cost = max((wall(r, mode) for r in rows), default=0)
            for horizon in HORIZONS:
                decisions.append({
                    "state": state, "mode": mode, "reuse": horizon,
                    **decide(horizon, gain, cost),
                    "including_model_required_reuses": decide(
                        horizon, gain, cost + proposals[state]["wall_s"],
                    )["required_reuses"],
                })
    _write_json(out / "calibration.json", calibration)
    _write_json(out / "frozen_decisions.json", decisions)
    print("Decisions frozen; measuring unseen sizes in both modes.", flush=True)
    for index, (state, parent) in enumerate(STATES.items()):
        probe = proposals[state]["selected"]
        holdout[state] = []
        if probe is None:
            continue
        for k, size in enumerate(HOLDOUT):
            order = ("resident", "spawn") if (index + k) % 2 == 0 else ("spawn", "resident")
            holdout[state].append(matched(
                binary, parent, probe, size, args.pairs, args.seed + 100 + index * 10 + k, order,
            ))
    _write_json(out / "holdout.json", holdout)
    for d in decisions:
        state, mode, horizon = d["state"], d["mode"], d["reuse"]
        timer = "spawn" if mode == "spawn" else "resident"
        for row in holdout[state]:
            effect = row[timer]["effect"]
            promoted = qualifies([effect])
            spent = wall(row, mode)
            gross = horizon * saving(effect, conservative=False) / 1e6 if promoted else 0
            net = gross - spent
            audit.append({
                **d, "size": effect["size"], "holdout_promoted": promoted, "holdout_probe_wall_s": spent,
                "always_probe_net_s": net, "gate_net_s": net if d["probe"] else 0,
                "gate_net_including_model_s": (net if d["probe"] else 0) - proposals[state]["wall_s"],
                "saved_unprofitable_probe": not d["probe"] and net <= 0,
                "missed_profitable_probe": not d["probe"] and net > 0,
            })
    _write_json(out / "summary.json", {
        "invalid_proposals": [state for state, row in proposals.items() if row["selected"] is None],
        "audit": audit,
        "median_probe_cost_s": {mode: statistics.median(values) if (
            values := [wall(row, mode) for rows in holdout.values() for row in rows]
        ) else None for mode in MODES},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arch", default="sm_120")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--fixed-control", action="store_true",
                        help="replace LLM proposals with the existing padded-32 heuristic")
    args = parser.parse_args()
    if args.pairs < 2:
        parser.error("--pairs must be >= 2")
    print("Measuring matched cold-spawn and resident CUDA probe costs, then auditing a frozen gate.", flush=True)
    run(args)
