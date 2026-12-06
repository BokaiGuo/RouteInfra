#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Calibrate decode admission priority and host KV residency independently."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import signal
import sqlite3
import statistics
import subprocess
import sys
from threading import Event
import time
from urllib.request import Request, urlopen

from probe_sglang_host_kv import audit_nsys
from run_sglang_kv_prefill_crossover import LAUNCH


def dump(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def generate(port, token, length, count=1, priority=None, started=None, *, rid=None, retain_ids=False):
    body = {"input_ids": [token] * length, "stream": True,
            "sampling_params": {"temperature": 0, "max_new_tokens": count, "ignore_eos": True}}
    if priority is not None:
        body["priority"] = priority
    if rid is not None:
        body["rid"] = rid
    request = Request(f"http://127.0.0.1:{port}/generate", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
    submitted = time.monotonic_ns()
    first, last, done = None, None, False
    begin = time.time_ns()
    ids = []
    gaps = []
    with urlopen(request, timeout=30) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            row = json.loads(data)
            if "error" in row:
                raise RuntimeError(row["error"])
            meta = row["meta_info"]
            new_ids = row["output_ids"]
            if not new_ids or not meta["completion_tokens"]:
                continue
            now = time.monotonic_ns()
            if first is None:
                first = now
                if started is not None:
                    started.set()
            else:
                gaps.append((now - last) / 1e6)
            last = now
            ids.extend(new_ids)
    if (not done or first is None or meta["prompt_tokens"] != length
            or meta["completion_tokens"] != count or len(ids) < count
            or any(x != token for x in ids[:-count])):
        raise ValueError(f"stream token contract failed: {length=} {count=} {len(ids)=} {meta=}")
    return {
        "start_unix_ns": begin, "end_unix_ns": time.time_ns(),
        "submitted_ns": submitted, "first_ns": first, "last_ns": last,
        "completed_ns": time.monotonic_ns(),
        "ttft_ms": (first - submitted) / 1e6, "decode_ms": (last - first) / 1e6,
        "max_stream_gap_ms": max(gaps, default=0.0), "tokens": count,
        "cached_tokens": meta["cached_tokens"],
        "output_digest": hashlib.sha256(json.dumps(ids[-count:]).encode()).hexdigest(),
        **({"output_ids": ids[-count:]} if retain_ids else {}),
    }


def priority_trial(port, root, length, count, priority, stagger, *, continuation=None):
    with ThreadPoolExecutor(4) as pool:
        events = [Event(), Event()]
        jobs = {f"running{i}": pool.submit(generate, port, root+i, length, count+i*stagger, 0, ev)
                for i, ev in enumerate(events)}
        if not all(ev.wait(timeout=10) for ev in events):
            raise RuntimeError("active decode barrier timed out")
        jobs["queued"] = pool.submit(generate, port, root+2, length, count, 0)
        time.sleep(.025)
        jobs["target"] = pool.submit(generate, port, root+3, 128, 1, priority)
        if continuation is not None:
            jobs["target"].result()
            pause, prompt, output = continuation
            time.sleep(pause)
            jobs["resume"] = pool.submit(generate, port, root+4, prompt, output, priority)
        return {key: job.result() for key, job in jobs.items()}


def queue_valid(row):
    target, queued = row["target"], row["queued"]
    return (queued["submitted_ns"] < target["submitted_ns"] < queued["first_ns"]
            and all(row[key]["first_ns"] < target["submitted_ns"] < row[key]["last_ns"]
                    for key in ("running0", "running1")))


def priority_pilot(port, out, stagger):
    pairs = []
    for family, (length, count) in enumerate(((384, 128), (576, 160))):
        for trial in range(8):
            # Reverse presentation order; prefix reuse is disabled in both arms.
            order = (0, 10) if trial % 2 == 0 else (10, 0)
            root = 17000 + family * 1024 + trial * 16
            arms = {str(p): priority_trial(port, root, length, count, p, stagger) for p in order}
            pairs.append({"family": family, "trial": trial, "order": order, "arms": arms,
                          "queue_valid": all(queue_valid(row) for row in arms.values())})
            dump(out / "priority_pairs.json", pairs)
    return pairs


def kv_pilot(port, out, block):
    rows = {}
    for family, length in enumerate((1536, 1760)):
        for trial in range(3):
            token = 21000 + 100 * block + 20 * family + 4 * trial
            for role, offset in (("cold", 0), ("hot", 0), ("pressure1", 1),
                                 ("pressure2", 2), ("resume", 0), ("hot_after", 0)):
                rows[f"{family}/{trial}/{role}"] = generate(port, token+offset, length)
            controlled = [rows[f"{family}/{trial}/{r}"]["output_digest"]
                          for r in ("cold", "hot", "resume", "hot_after")]
            if len(set(controlled)) != 1:
                raise ValueError("KV warm/cold output parity failed")
    dump(out / "requests.json", rows)
    return rows


def profile_coverage(database, rows):
    """A zero-copy result is uninterpretable without an observed kernel in its window."""
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        (epoch,), = db.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME")
        counts = {}
        for key, row in rows.items():
            counts[key], = db.execute(
                "SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start>=? AND end<=?",
                (row["start_unix_ns"] - epoch, row["end_unix_ns"] - epoch),
            ).fetchone()
    if not counts or not all(counts.values()):
        raise ValueError("CUDA kernel activity missing in one or more request windows")
    return counts


def summarize_kv(directory):
    summary = []
    for block in range(2):
        arms = {}
        for slots in (4096, 8192):
            out = directory / f"kv-{block}-{slots}"
            rows = json.loads((out / "requests.json").read_text())
            copies = audit_nsys(out / "cuda.sqlite", out / "requests.json")
            coverage = profile_coverage(out / "cuda.sqlite", rows)
            arms[slots] = (rows, copies, coverage)
        small, large = arms[4096], arms[8192]
        if small[0].keys() != large[0].keys():
            raise ValueError("incomplete KV pairs")
        if any(row["output_digest"] != large[0][k]["output_digest"] for k, row in small[0].items()):
            raise ValueError("KV token parity across pools failed")
        for family in range(2):
            keys = [k for k in small[0] if k.startswith(f"{family}/") and k.endswith("/resume")]
            summary.append({"block": block, "family": family, "pairs": len(keys), "arms": {
                slots: {
                    "h2d_bytes": [copies[k]["bytes"] for k in keys],
                    "h2d_copy_ms": [copies[k]["sum_copy_ms"] for k in keys],
                    "median_resume_ttft_ms": statistics.median(rows[k]["ttft_ms"] for k in keys),
                    "min_gpu_kernels_per_request_window": min(coverage.values()),
                    "max_hot_control_h2d_bytes": max(copies[k]["bytes"] for k in rows
                                                     if k.endswith(("/hot", "/hot_after"))),
                } for slots, (rows, copies, coverage) in arms.items()}})
    return summary


def run(args, out, slots=None, block=0, *, priority_collect=None, extra_args=(), dtype="float16",
        kv_collect=None, profile_priority=False, profile_kv=True, launch=LAUNCH):
    out.mkdir()
    is_kv = slots is not None
    command = [
        sys.executable, "-c", launch, "--model-path", str(args.model), "--host", "127.0.0.1",
        "--port", str(args.port), "--disable-cuda-graph", "--context-length", "4096",
        "--max-total-tokens", str(slots or 4096), "--chunked-prefill-size", "2048",
        "--dtype", dtype, "--mem-fraction-static", ".75", "--random-seed", "20261206",
    ]
    if is_kv:
        command += ["--max-running-requests", "16", "--page-size", "16", "--enable-hierarchical-cache",
                    "--hicache-size", "2", "--hicache-io-backend", "direct",
                    "--hicache-write-policy", "write_through"]
    else:
        command += ["--max-running-requests", "2", "--schedule-policy", "fcfs", "--disable-radix-cache",
                    "--enable-priority-scheduling", "--priority-scheduling-preemption-threshold", "100000"]
    command.extend(extra_args)
    if (is_kv and profile_kv) or profile_priority:
        command = ["nsys", "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
                   f"--duration={getattr(args, 'profile_seconds', 27)}", "--kill=sigterm",
                   "--export=sqlite", "-o", str(out / "cuda"), *command]
    dump(out / "command.json", command)
    log_path = out / "server.log"
    with log_path.open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                   env=os.environ | {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
        try:
            deadline = time.monotonic() + getattr(args, "ready_timeout", 22.5)
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"server exited: {log_path}")
                if "server is fired up" in log_path.read_text(errors="replace"):
                    break
                time.sleep(.25)
            else:
                raise TimeoutError(f"server did not become ready: {log_path}")
            generate(args.port, 16000, 128, 8)
            if is_kv:
                rows = kv_collect(args.port, out) if kv_collect else kv_pilot(args.port, out, block)
                if not profile_kv:
                    return rows, None
                process.wait(timeout=getattr(args, "profile_seconds", 27) + 15)
                copies = audit_nsys(out / "cuda.sqlite", out / "requests.json")
                dump(out / "copies.json", copies)
                return rows, copies
            if priority_collect is not None:
                rows = priority_collect(args.port, out)
                if profile_priority:
                    process.wait(timeout=args.profile_seconds + 15)
                return rows
            return priority_pilot(args.port, out, args.stagger)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def priority_summary(pairs):
    result = []
    for family in range(2):
        rows = [p for p in pairs if p["family"] == family]
        metrics = {p: {} for p in ("0", "10")}
        for p in metrics:
            values = [r["arms"][p] for r in rows]
            metrics[p] = {
                "target_ttft_ms": statistics.median(r["target"]["ttft_ms"] for r in values),
                "queued_ttft_ms": statistics.median(r["queued"]["ttft_ms"] for r in values),
                "running_decode_ms": statistics.median(r[k]["decode_ms"] for r in values
                                                     for k in ("running0", "running1")),
                "running_max_stream_gap_ms": max(r[k]["max_stream_gap_ms"] for r in values
                                                 for k in ("running0", "running1")),
                "target_first_before_queued": sum(r["target"]["first_ns"] < r["queued"]["first_ns"]
                                                  for r in values),
            }
        result.append({"family": family, "pairs": len(rows), "queue_valid_pairs": sum(
            r["queue_valid"] for r in rows), "arms": metrics, "output_mismatches": sum(
            r["arms"]["0"][k]["output_digest"] != r["arms"]["10"][k]["output_digest"]
            for r in rows for k in r["arms"]["0"]), "median_paired_target_ttft_savings_ms":
            statistics.median(r["arms"]["0"]["target"]["ttft_ms"] -
                              r["arms"]["10"]["target"]["ttft_ms"] for r in rows)})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18797)
    parser.add_argument("--stagger", type=int, default=64,
                        help="extra output tokens for running decoder 1 (0 is a synchronous-free control)")
    parser.add_argument("--experiment", choices=("kv", "priority", "audit-kv"), required=True)
    args = parser.parse_args()
    args.out_dir = args.out_dir.resolve()
    if args.experiment == "audit-kv":
        result = summarize_kv(args.out_dir)
        dump(args.out_dir / "summary.json", result)
        print(json.dumps(result, indent=2))
        return
    if args.model is None or not args.model.is_dir():
        parser.error("--model must be a local checkpoint")
    args.out_dir.mkdir(parents=True)
    if args.experiment == "priority":
        print("Priority 0 vs 10 at the waiting queue under two active decoders; no preemption.", flush=True)
        out = args.out_dir / "priority"
        result = priority_summary(run(args, out))
        dump(out / "protocol.json", {"stagger_extra_tokens": args.stagger, "preemption": False,
                                     "pairs_per_family": 8, "target_client_delay_ms": 25})
        dump(out / "summary.json", result)
        print(json.dumps(result, indent=2))
    else:
        for block, order in enumerate(((4096, 8192), (8192, 4096))):
            for slots in order:
                print(f"Block {block}: HiCache with {slots} GPU token slots, real H2D attribution.", flush=True)
                out = args.out_dir / f"kv-{block}-{slots}"
                rows, copies = run(args, out, slots, block)
                print(json.dumps({k: {"request_ms": row["ttft_ms"], **copies[k]}
                                  for k, row in rows.items() if k.endswith("/resume")}), flush=True)


if __name__ == "__main__":
    main()
