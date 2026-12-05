#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SGLang single-factor crossover calibration on synthetic token workloads."""

import argparse
import concurrent.futures
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

ARMS = {"keep": (2048, 4096), "prefill": (512, 4096), "kv": (2048, 8192)}
ORDERS = (("keep", "prefill", "kv"), ("prefill", "kv", "keep"), ("kv", "keep", "prefill"))
FAMILIES = ((1536, 1536, 128), (1664, 1728, 192))
LAUNCH = """
import sys
import torch
import sglang.srt.server_args as args
assert torch.cuda.device_count() == 1
args.get_device_memory_capacity = lambda device: torch.cuda.get_device_properties(0).total_memory // (1024*1024)
from sglang.srt.entrypoints.http_server import launch_server
launch_server(args.prepare_server_args(sys.argv[1:]))
"""


def generate(port, token, length, due):
    payload = json.dumps({
        "input_ids": [token] * length, "stream": True,
        "sampling_params": {"temperature": 0, "max_new_tokens": 1},
    }).encode()
    req = Request(f"http://127.0.0.1:{port}/generate", payload, {"Content-Type": "application/json"})
    time.sleep(max(0, due - time.monotonic()))
    sent = time.monotonic()
    first = None
    event = None
    done = False
    with urlopen(req, timeout=30) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            value = json.loads(data)
            if "error" in value:
                raise ValueError("generation failed")
            if value.get("output_ids"):
                if first is not None:
                    raise ValueError("unexpected additional output")
                first, event = time.monotonic(), value
    if not done or event is None:
        raise ValueError("missing token or stream terminator")
    meta = event["meta_info"]
    ids = event["output_ids"]
    # This SGLang detokenizer exposes a short prompt suffix before the new ID.
    if (meta["prompt_tokens"] != length or meta["completion_tokens"] != 1
            or ids[:-1] != [token] * (len(ids) - 1) or len(ids) > length + 1):
        raise ValueError(f"token count mismatch: expected prompt={length}, "
                         f"observed {meta['prompt_tokens']}, "
                         f"completion={meta['completion_tokens']}, ids={event['output_ids']}")
    return {"token": token, "length": length, "output": ids[-1],
            "cached": meta["cached_tokens"], "ttft_ms": (first - due) * 1000,
            "client_ttft_ms": (first - sent) * 1000, "lag_ms": (sent - due) * 1000,
            "complete_ms": (time.monotonic() - due) * 1000}


def collect(port, block):
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for family, (length, pressure, short) in enumerate(FAMILIES):
            for trial in range(5):
                root = 12001 + 1000 * block + 200 * family + 16 * trial
                a = {}
                due = time.monotonic() + .025
                jobs = [(key, pool.submit(generate, port, root + i, n, due + delta))
                        for i, (key, n, delta) in enumerate((
                            ("blocker0", length, 0), ("blocker1", length, 0),
                            ("target", short, .004)))]
                for key, job in jobs:
                    a[key] = job.result()
                b = {}
                for name, offset, n in (("prime", 4, length), ("pressure0", 5, pressure),
                                        ("pressure1", 6, pressure), ("target", 4, length)):
                    b[name] = generate(port, root + offset, n, time.monotonic() + .003)
                if b["prime"]["output"] != b["target"]["output"]:
                    raise ValueError("resumed output differs from cold output")
                yield {"block": block, "family": family, "trial": trial, "A": a, "B": b}


def start_collect(args, arm, block, out):
    chunk, slots = ARMS[arm]
    command = [
        sys.executable, "-c", LAUNCH, "--model-path", str(args.model), "--host", "127.0.0.1",
        "--port", str(args.port), "--disable-cuda-graph", "--context-length", "4096",
        "--max-total-tokens", str(slots), "--chunked-prefill-size", str(chunk), "--max-running-requests", "16",
        "--page-size", "16", "--enable-hierarchical-cache", "--hicache-size", "2",
        "--hicache-io-backend", "direct", "--hicache-write-policy", "write_through", "--dtype", "float16",
        "--mem-fraction-static", ".75", "--random-seed", "20261206",
    ]
    log_path = out / f"{block}-{arm}.log"
    with log_path.open("w") as log:
        start = time.monotonic()
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                env=os.environ | {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
        try:
            for _ in range(100):
                if proc.poll() is not None:
                    raise RuntimeError(f"engine exited: {log_path}")
                if "server is fired up" in log_path.read_text(errors="replace"):
                    break
                time.sleep(.5)
            else:
                raise TimeoutError(f"engine warmup expired: {log_path}")
            generate(args.port, 11000, 2048, time.monotonic())
            if proc.poll() is not None:
                raise RuntimeError("engine exited during explicit warmup")
            ready_s = time.monotonic() - start
            with (out / f"{block}-{arm}.jsonl").open("x") as stream:
                for row in collect(args.port, block):
                    stream.write(json.dumps(row | {"arm": arm, "startup_s": ready_s}) + "\n")
                    stream.flush()
        finally:
            stop = time.monotonic()
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            (out / f"{block}-{arm}-process.json").write_text(json.dumps({
                "command": command, "shutdown_s": time.monotonic() - stop, "exit": proc.returncode,
            }, indent=2) + "\n")


def summarize(out):
    rows = [json.loads(line) for path in sorted(out.glob("*.jsonl")) for line in path.read_text().splitlines()]
    paired = {}
    for row in rows:
        key = (row["block"], row["family"], row["trial"])
        paired.setdefault(key, {})[row["arm"]] = row
    if not paired or any(set(arms) != set(ARMS) for arms in paired.values()):
        raise ValueError("incomplete crossover")
    output_mismatches = 0
    contrasts = {}
    for family in range(len(FAMILIES)):
        cells = [arms for key, arms in sorted(paired.items()) if key[1] == family]
        for workload in ("A", "B"):
            for arm in ARMS:
                output_mismatches += sum(
                    outcomes["keep"][workload][k]["output"] != outcomes[arm][workload][k]["output"]
                    for outcomes in cells for k in outcomes["keep"][workload]
                )
                values = [c[arm][workload]["target"]["ttft_ms"] for c in cells]
                savings = [c["keep"][workload]["target"]["ttft_ms"] - c[arm][workload]["target"]["ttft_ms"] for c in cells]
                contrasts[f"{family}/{workload}/{arm}"] = {
                    "median_target_ttft_ms": statistics.median(values),
                    "median_paired_savings_ms": statistics.median(savings),
                    "p95_target_ttft_ms": sorted(values)[math.ceil(.95 * len(values)) - 1],
                    "median_all_request_completion_sum_ms": statistics.median(
                        sum(r["complete_ms"] for r in c[arm][workload].values()) for c in cells),
                    "wins": sum(x > 0 for x in savings), "n": len(values),
                    "target_cached": sorted({c[arm][workload]["target"]["cached"] for c in cells}),
                    "peak_client_lag_ms": max(r["lag_ms"] for c in cells for r in c[arm][workload].values()),
                }
    summary = {"paired_cells": len(paired), "requests": len(rows) * 7,
               "output_mismatches": output_mismatches, "contrasts": contrasts}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18796)
    args = parser.parse_args()
    if not args.model.is_dir():
        parser.error("provide a local model snapshot")
    args.out_dir.mkdir(parents=True)
    (args.out_dir / "protocol.json").write_text(json.dumps(
        {"arms": ARMS, "orders": ORDERS, "families": FAMILIES, "repeats": 5,
         "target_injection_tolerance_ms": 2, "hypothesis": "A favors prefill; B favors KV",
         "note": "mechanism calibration, no planner or production SLO"}, indent=2) + "\n")
    for block, order in enumerate(ORDERS):
        for arm in order:
            print(f"block {block} {arm}: paired prefill pressure and KV resume", flush=True)
            start_collect(args, arm, block, args.out_dir)
    print(json.dumps(summarize(args.out_dir), indent=2))


if __name__ == "__main__":
    main()
