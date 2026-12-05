#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fixed-input, counterbalanced causal attention timing and kernel audit."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import statistics as stats
import subprocess
import sys
import time

from run_cuda_first_profit import CONFIGS, REPEATS, attention_inputs
from run_cuda_wall_budget_transfer import _write_json, sha256_file

SIZES = (307, 365, 423, 1021, 2101)
SESSIONS = (0, 1, 2)
ROUNDS = 6
MODES = ("eager", "graph")
C, F = (x[0] for x in CONFIGS)


def schedule(session, n):
    rng = random.Random(46811 + session * 317 + n)
    for i in range(ROUNDS):
        modes = list(MODES)
        rng.shuffle(modes)
        roles = ["confirm", "audit"]
        if i % 2:
            roles.reverse()
        for mode in modes:
            for role in roles:
                orders = [(C, F), (F, C)] * 2
                rng.shuffle(orders)
                yield i, mode, role, orders


def signal(pairs):
    incumbent = stats.median(p[C] for p in pairs)
    flash = stats.median(p[F] for p in pairs)
    delta = stats.median(p[C] - p[F] for p in pairs)
    floor = max(.25, .03 * incumbent)
    return {"cudnn_us": incumbent, "flash_us": flash, "saving_us": delta,
            "winner": F if delta > floor else C if delta < -floor else "tie"}


def summarize(sessions):
    output = {}
    for mode in MODES:
        cells = [s for s in sessions if any(r["mode"] == mode for r in s["blocks"])]
        contrasts = []
        for s in cells:
            for k in range(ROUNDS):
                b = {r["role"]: r for r in s["blocks"] if r["mode"] == mode and r["round"] == k}
                if set(b) != {"confirm", "audit"}:
                    raise ValueError("incomplete interleaved pair of blocks")
                a, h = (b[key]["signal"]["winner"] for key in ("confirm", "audit"))
                contrasts.append({"size": s["size"], "session": s["session"], "round": k,
                                  "transition": f"{a}->{h}"})
        transitions = Counter(r["transition"] for r in contrasts)
        per_shape = {}
        for n in SIZES:
            ss = [s for s in cells if s["size"] == n]
            if not ss:
                continue
            blocks = [r for s in ss for r in s["blocks"] if r["mode"] == mode]
            pairs = [p for r in blocks for p in r["pairs"]]
            per_shape[n] = {
                "all": signal(pairs), "winners": dict(Counter(r["signal"]["winner"] for r in blocks)),
                "by_first": {c: signal([p for p in pairs if p["first"] == c]) for c in (C, F)},
                "session_signals": [signal([p for r in s["blocks"] if r["mode"] == mode for p in r["pairs"]])
                                    for s in ss],
            }
        output[mode] = {
            "comparisons": len(contrasts), "transitions": dict(transitions),
            "opposite_winners": transitions[f"{C}->{F}"] + transitions[f"{F}->{C}"],
            "by_shape": per_shape, "paired_blocks": contrasts,
        }
    return output


def child(out, n, session, trace=None):
    import pynvml as nv
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention as sdpa

    torch.backends.cuda.matmul.allow_tf32 = False
    uuid = torch.cuda.get_device_properties(0).uuid
    nv.nvmlInit()
    try:
        gpu = nv.nvmlDeviceGetHandleByUUID(str(uuid))

        def telemetry():
            return {"monotonic_ns": time.monotonic_ns(),
                    "sm_mhz": nv.nvmlDeviceGetClockInfo(gpu, nv.NVML_CLOCK_SM),
                    "memory_mhz": nv.nvmlDeviceGetClockInfo(gpu, nv.NVML_CLOCK_MEM),
                    "temp_c": nv.nvmlDeviceGetTemperature(gpu, nv.NVML_TEMPERATURE_GPU),
                    "pstate": nv.nvmlDeviceGetPerformanceState(gpu)}

        qkv, ref = attention_inputs(n, 46103 + n)
        digest = hashlib.sha256()
        for x in qkv:
            digest.update(x.cpu().numpy().tobytes())
        backend = {C: SDPBackend.CUDNN_ATTENTION, F: SDPBackend.FLASH_ATTENTION}

        def eager(name):
            with sdpa_kernel(backend[name]):
                return sdpa(*qkv, is_causal=True)

        def check(x):
            torch.testing.assert_close(x.float(), ref, atol=.003, rtol=.003)

        # Reverse which plan is initialized first in session 1.
        startup = (C, F) if session % 2 == 0 else (F, C)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for c in startup:
                for _ in range(8):
                    check(eager(c))
        stream.synchronize()
        graphs = {}
        graph_errors = {}
        for c in startup:
            try:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream), sdpa_kernel(backend[c]):
                    outputs = [sdpa(*qkv, is_causal=True) for _ in range(REPEATS)]
                graph.replay()
                check(outputs[-1])
                graphs[c] = (graph, outputs)
            except (RuntimeError, NotImplementedError) as e:
                graph_errors[c] = str(e)

        if trace:
            mode, c = trace
            if mode == "graph" and c not in graphs:
                raise RuntimeError(graph_errors[c])
            torch.cuda.synchronize()
            torch.cuda.profiler.start()
            try:
                if mode == "eager":
                    output = eager(c)
                else:
                    graphs[c][0].replay()
                    output = graphs[c][1][-1]
                torch.cuda.synchronize()
            finally:
                torch.cuda.profiler.stop()
            check(output)
            return

        def sample(mode, c):
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            if mode == "eager":
                with sdpa_kernel(backend[c]):
                    for _ in range(4):
                        sdpa(*qkv, is_causal=True)
                    a.record()
                    # Keep this launch loop consistent with the previous harness.
                    for _ in range(REPEATS):
                        output = sdpa(*qkv, is_causal=True)
                    b.record()
            else:
                graph, outputs = graphs[c]
                graph.replay()
                a.record()
                graph.replay()
                b.record()
                output = outputs[-1]
            b.synchronize()
            check(output)
            return 1000 * a.elapsed_time(b) / REPEATS

        blocks = []
        for k, mode, role, orders in schedule(session, n):
            if mode == "graph" and len(graphs) != 2:
                continue
            before = telemetry()
            pairs = [{"first": order[0], **{c: sample(mode, c) for c in order}} for order in orders]
            blocks.append({"round": k, "mode": mode, "role": role, "pairs": pairs,
                           "signal": signal(pairs), "before": before, "after": telemetry()})

        _write_json(out, {"size": n, "session": session, "qkv_sha256": digest.hexdigest(),
                          "startup_order": startup, "blocks": blocks,
                          "graph_capture_errors": graph_errors, "gpu_uuid": str(uuid),
                          "torch": torch.__version__, "cuda": torch.version.cuda,
                          "cudnn": torch.backends.cudnn.version()})
    finally:
        nv.nvmlShutdown()


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    job = [(n, s) for n in SIZES for s in SESSIONS]
    random.Random(46813).shuffle(job)
    _write_json(out / "protocol.json", {
        "jobs": job, "modes": MODES, "rounds": ROUNDS, "repeats_per_sample": REPEATS,
        "scope": "targeted mechanism replay, not independent population or routing test",
        "winner": "paired median gap > max(0.25 us, 3% of cuDNN median) in either direction",
        "qkv": "same shape seed across all sessions; verified SHA256 across processes",
        "runner_hash": sha256_file(Path(__file__)), "gpu": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"], text=True).strip(),
    })
    rows = []
    for n, s in job:
        print(f"Fixed-input replay: length={n}, process session={s}", flush=True)
        receipt = out / f"n{n}-s{s}.json"
        subprocess.run([sys.executable, __file__, "--output", str(receipt), "--child", str(n), str(s)],
                       check=True, timeout=90)
        rows.append(json.loads(receipt.read_text()))
    for n in SIZES:
        if len({r["qkv_sha256"] for r in rows if r["size"] == n}) != 1:
            raise ValueError(f"Q/K/V changed at length {n}")
    _write_json(out / "summary.json", summarize(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--child", nargs=2, type=int, help=argparse.SUPPRESS)
    parser.add_argument("--trace", nargs=2, help="isolated Nsight Systems capture: mode backend")
    args = parser.parse_args()
    if args.child:
        child(args.output, *args.child, trace=args.trace)
    else:
        run(args.output)
