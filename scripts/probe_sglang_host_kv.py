#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Isolated SGLang HiCache pilot; records cold, hot and pressure-resume controls."""

import argparse
import gzip
import json
import sqlite3
import time
from pathlib import Path
from urllib.request import Request, urlopen


def summarize_profile(path):
    with gzip.open(path, "rt") as stream:
        events = json.load(stream)["traceEvents"]
    copies = [e for e in events if e.get("cat") == "gpu_memcpy"
              and "htod" in e.get("name", "").lower()]
    large = [e for e in copies if e.get("args", {}).get("bytes", 0) >= 4096]
    gpu_activity = any(e.get("cat") in {"kernel", "gpu_memcpy", "gpu_memset"}
                       for e in events)
    calls = [e for e in events if e.get("cat") == "cpu_op"
             and e.get("name") == "sgl_kernel::transfer_kv_direct"]
    return {
        "gpu_activity_observed": gpu_activity,
        "direct_kv_cpu_calls": len(calls),
        "h2d_events": len(copies) if gpu_activity else None,
        "large_h2d_events": len(large) if gpu_activity else None,
        "large_h2d_bytes": sum(e["args"]["bytes"] for e in large) if gpu_activity else None,
        "large_h2d_sum_us": sum(e.get("dur", 0) for e in large) if gpu_activity else None,
    }


def audit_nsys(database, receipt):
    """Attribute completed CUDA H2D copies to non-overlapping request windows."""
    rows = json.loads(receipt.read_text())
    windows = [(name, row["start_unix_ns"], row["end_unix_ns"])
               for name, row in rows.items()]
    if not windows or any(start >= end for _, start, end in windows) or any(
        a[2] > b[1] for a, b in zip(windows, windows[1:])
    ):
        raise ValueError("expected ordered, non-overlapping request windows")
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        (epoch,), = db.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME")
        (kind,), = db.execute(
            "SELECT id FROM ENUM_CUDA_MEMCPY_OPER WHERE name = 'CUDA_MEMCPY_KIND_HTOD'"
        )
        result = {}
        for name, start, end in windows:
            copies, size, duration = db.execute(
                "SELECT count(*), coalesce(sum(bytes),0), coalesce(sum(end-start),0) "
                "FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=? AND bytes>=4096 "
                "AND start>=? AND end<=?", (kind, start - epoch, end - epoch),
            ).fetchone()
            result[name] = {"copies": copies, "bytes": size, "sum_copy_ms": duration / 1e6}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--audit-nsys", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if args.audit_nsys is not None:
        if args.receipt is None:
            parser.error("--audit-nsys requires --receipt")
        print(json.dumps(audit_nsys(args.audit_nsys, args.receipt), indent=2))
        return
    if args.port is None or args.out is None:
        parser.error("live mode requires --port and --out")
    if not 1 <= args.port <= 65535:
        parser.error("invalid local port")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)

    def post(path, body):
        with urlopen(Request(f"http://127.0.0.1:{args.port}{path}",
                             json.dumps(body).encode(),
                             {"Content-Type": "application/json"}), timeout=35) as stream:
            return stream.read()

    def request(which):
        # Native input_ids avoids a chat template changing prefix identity.
        token = 1000 + (args.seed % 500) * 8 + which
        started = time.monotonic()
        start_unix_ns = time.time_ns()
        response = json.loads(post("/generate", {
            "input_ids": [token] * 1536,
            "sampling_params": {"temperature": 0, "max_new_tokens": 1},
        }))
        meta = response["meta_info"]
        if meta["prompt_tokens"] != 1536 or meta["completion_tokens"] != 1:
            raise ValueError("request token contract failed")
        return {"wall_ms": (time.monotonic() - started) * 1000,
                "start_unix_ns": start_unix_ns, "end_unix_ns": time.time_ns(),
                "cached_tokens": meta["cached_tokens"], "text": response["text"]}

    rows = {}
    for name, which in (("cold", 0), ("hot", 0), ("pressure_1", 1),
                        ("pressure_2", 2), ("resume", 0), ("hot_after", 0)):
        trace = args.profile and not name.startswith("pressure")
        directory = args.out / name
        if trace:
            directory.mkdir()
            post("/start_profile", {"output_dir": str(directory), "activities": ["CPU", "GPU"]})
        try:
            rows[name] = request(which)
        finally:
            if trace:
                post("/stop_profile", {})
        if trace:
            files = sorted(directory.glob("*.json.gz"))
            if len(files) != 1:
                raise ValueError(f"{name}: expected one GPU trace, found {len(files)}")
            rows[name]["profile"] = summarize_profile(files[0])
        (args.out / "receipt.json").write_text(json.dumps(rows, indent=2) + "\n")
    if len({rows[k]["text"] for k in ("cold", "hot", "resume", "hot_after")}) != 1:
        raise ValueError("target warm/cold output mismatch")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
