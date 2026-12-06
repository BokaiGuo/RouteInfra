#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run a tiny real-SGLang cache-pressure witness under LRU and LFU.

This is a runtime-path sanity check only. It does not replay FreeInference,
count internal radix-node evictions, or validate the flat-block model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.request import Request, urlopen


sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_sglang_kv_prefill_crossover import LAUNCH  # noqa: E402


PROMPT_TOKENS = 224
TOKEN_IDS = {"A": 111, "B": 222, "C": 333}
ORDER = ("A_first", "A_touch", "B", "C", "A_probe", "B_probe")


def instrument_scheduler(*args):
    """Importable scheduler hook that receipts HiRadixCache device victims."""
    import json
    import os
    from pathlib import Path

    from sglang.srt.managers.scheduler import run_scheduler_process
    from sglang.srt.mem_cache.hiradix_cache import HiRadixCache

    original_evict = HiRadixCache.evict
    original_match = HiRadixCache.match_prefix

    def append_receipt(kind, row):
        path = Path(os.environ[f"ROUTEINFRA_HIRADIX_{kind.upper()}"])
        with path.open("a") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")

    def receipt_match(cache, key, **kwargs):
        result = original_match(cache, key, **kwargs)
        token_ids = key.token_ids
        append_receipt(
            "matches",
            {
                "synthetic_prefix_id": token_ids[0] if token_ids else None,
                "query_tokens": len(token_ids),
                "device_hit_tokens": len(result.device_indices),
                "host_hit_tokens": result.host_hit_length,
            },
        )
        return result

    def receipt_evict(cache, num_tokens):
        leaves = cache._collect_leaves_device()
        candidates = [
            {
                "synthetic_prefix_id": (
                    node.key.token_ids[0]
                    if node.key and node.key.token_ids
                    else None
                ),
                "key_tokens": len(node.key) if node.key else 0,
                "hit_count": node.hit_count,
                "last_access_time": node.last_access_time,
                "host_backed": node.backuped,
                "lock_ref": node.lock_ref,
            }
            for node in leaves
        ]
        before = cache.evictable_size()
        result = original_evict(cache, num_tokens)
        row = {
            "requested_device_tokens": num_tokens,
            "device_tokens_freed": before - cache.evictable_size(),
            "candidates_before": candidates,
            "policy": type(cache.eviction_strategy).__name__,
        }
        append_receipt("evictions", row)
        return result

    HiRadixCache.evict = receipt_evict
    HiRadixCache.match_prefix = receipt_match
    return run_scheduler_process(*args)


def instrumented_launch() -> str:
    """Install an importable hook before SGLang spawns scheduler workers."""
    hook = f'''
import sys
sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
from validate_sglang_cache_policy_witness import instrument_scheduler
from sglang.srt.entrypoints import engine
engine.run_scheduler_process = instrument_scheduler
'''
    return LAUNCH.replace(
        "from sglang.srt.entrypoints.http_server import launch_server",
        hook + "\nfrom sglang.srt.entrypoints.http_server import launch_server",
    )


def generate(port: int, token: int) -> dict:
    body = {
        "input_ids": [token] * PROMPT_TOKENS,
        "stream": False,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": 1,
            "ignore_eos": True,
        },
    }
    request = Request(
        f"http://127.0.0.1:{port}/generate",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=60) as response:
        result = json.loads(response.read())
    if "error" in result:
        raise RuntimeError(result["error"])
    meta = result["meta_info"]
    output_ids = result["output_ids"]
    if meta["prompt_tokens"] != PROMPT_TOKENS or meta["completion_tokens"] != 1:
        raise ValueError("SGLang response violated the prompt/completion token contract")
    return {
        "prompt_tokens": meta["prompt_tokens"],
        "cached_tokens": meta["cached_tokens"],
        "completion_tokens": meta["completion_tokens"],
        "output_sha256": hashlib.sha256(
            json.dumps(output_ids).encode()
        ).hexdigest(),
    }


def post_json(port: int, path: str, body: dict) -> dict:
    request = Request(
        f"http://127.0.0.1:{port}{path}",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=30) as response:
        payload = response.read()
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return {"body": payload.decode(errors="replace")}


def profiled_generate(port: int, token: int, profile_dir: Path) -> dict:
    from probe_sglang_host_kv import summarize_profile

    profile_dir.mkdir(parents=True, exist_ok=False)
    post_json(
        port,
        "/start_profile",
        {"output_dir": str(profile_dir), "activities": ["CPU", "GPU"]},
    )
    try:
        row = generate(port, token)
    finally:
        post_json(port, "/stop_profile", {})
    traces = sorted(profile_dir.glob("*.json.gz"))
    if len(traces) != 1:
        raise ValueError(f"expected one profiler trace in {profile_dir}, found {len(traces)}")
    row["profile"] = summarize_profile(traces[0])
    return row


def run_policy(
    model: Path,
    policy: str,
    port: int,
    log_path: Path,
    *,
    cache_implementation: str,
    eviction_receipt: Path,
    match_receipt: Path,
    profile_root: Path,
) -> dict:
    command = [
        sys.executable,
        "-c",
        instrumented_launch() if cache_implementation == "hiradix" else LAUNCH,
    ]
    command += [
        "--model-path",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--disable-cuda-graph",
        "--context-length",
        "512",
        "--max-total-tokens",
        "512",
        "--max-running-requests",
        "4",
        "--chunked-prefill-size",
        "256",
        "--page-size",
        "16",
        "--dtype",
        "bfloat16",
        "--mem-fraction-static",
        ".75",
        "--radix-eviction-policy",
        policy,
        "--attention-backend",
        "flashinfer",
        "--random-seed",
        "20261206",
    ]
    if cache_implementation == "hiradix":
        command += [
            "--enable-hierarchical-cache",
            "--hicache-size",
            "1",
            "--hicache-write-policy",
            "write_through",
            "--hicache-io-backend",
            "direct",
        ]
    elif cache_implementation != "radix":
        raise ValueError(f"unsupported cache implementation: {cache_implementation}")
    eviction_receipt.unlink(missing_ok=True)
    match_receipt.unlink(missing_ok=True)
    with log_path.open("w") as log:
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=os.environ
            | {
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "ROUTEINFRA_HIRADIX_EVICTIONS": str(eviction_receipt),
                "ROUTEINFRA_HIRADIX_MATCHES": str(match_receipt),
            },
        )
        try:
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"SGLang {policy} server exited; inspect {log_path}")
                if "server is fired up" in log_path.read_text(errors="replace"):
                    break
                time.sleep(0.25)
            else:
                raise TimeoutError(f"SGLang {policy} startup timed out; inspect {log_path}")

            rows = {}
            sequence = (
                ("A_first", "A"),
                ("A_touch", "A"),
                ("A_touch", "A"),
                ("A_touch", "A"),
                ("B", "B"),
                ("C", "C"),
                ("A_probe", "A"),
                ("B_probe", "B"),
            )
            repetitions = {}
            for name, key in sequence:
                if name in {"A_probe", "B_probe"} and cache_implementation == "hiradix":
                    value = profiled_generate(
                        port,
                        TOKEN_IDS[key],
                        profile_root / f"{policy}-{name}",
                    )
                else:
                    value = generate(port, TOKEN_IDS[key])
                repetitions.setdefault(name, []).append(
                    value
                )
            rows = {name: values[-1] for name, values in repetitions.items()}
            rows["A_touch"]["repeat_count"] = len(repetitions["A_touch"])
            return {
                "requests": rows,
                "request_repetitions": repetitions,
                "evictions": [
                    json.loads(line)
                    for line in eviction_receipt.read_text().splitlines()
                    if line.strip()
                ] if eviction_receipt.exists() else [],
                "matches": [
                    json.loads(line)
                    for line in match_receipt.read_text().splitlines()
                    if line.strip()
                ] if match_receipt.exists() else [],
            }
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def summarize(observations: dict[str, dict]) -> dict:
    if set(observations) != {"lru", "lfu"}:
        raise ValueError("both isolated LRU and LFU observations are required")
    for policy, run in observations.items():
        rows = run["requests"] if "requests" in run else run
        if set(rows) != set(ORDER):
            raise ValueError(f"incomplete {policy} request sequence")
        if rows["A_touch"]["cached_tokens"] < PROMPT_TOKENS - 16:
            raise ValueError(f"{policy}: repeated-prefix cache-hit witness failed")

    same_policy_output = all(
        len({
            (observations[policy]["requests"] if "requests" in observations[policy]
             else observations[policy])[key]["output_sha256"]
            for policy in observations
        }) == 1
        for key in ORDER
    )
    victim_misses = {
        policy: {
            key: (observations[policy]["requests"] if "requests" in observations[policy]
                  else observations[policy])[key]["cached_tokens"] == 0
            for key in ("A_probe", "B_probe")
        }
        for policy in observations
    }
    eviction_policy_differs = (
        observations["lru"].get("evictions") != observations["lfu"].get("evictions")
        if "evictions" in observations["lru"] and "evictions" in observations["lfu"]
        else None
    )
    return {
        "warm_hit_witness_passed": True,
        "cross_policy_output_parity": same_policy_output,
        "post_pressure_zero_cached_tokens": victim_misses,
        "lru_lfu_post_pressure_outcome_differs": (
            victim_misses["lru"] != victim_misses["lfu"]
        ),
        "internal_radix_eviction_count_observed": all(
            "evictions" in run for run in observations.values()
        ),
        "eviction_receipts_differ": eviction_policy_differs,
        "interpretation": (
            "HiRadixCache request-level cached_tokens includes device and host hits; "
            "eviction receipts and H2D activity are required to distinguish them."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18977)
    parser.add_argument(
        "--cache-implementation",
        choices=("radix", "hiradix"),
        default="radix",
        help="radix is the prior pilot; hiradix enables the actual host-tier/LFU path",
    )
    args = parser.parse_args()
    model = args.model.resolve(strict=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    import torch
    import sglang

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; no live engine run was attempted")
    gpu = torch.cuda.get_device_properties(0)
    observations = {}
    for offset, policy in enumerate(("lru", "lfu")):
        observations[policy] = run_policy(
            model,
            policy,
            args.port + offset,
            args.out.parent / f"{args.out.stem}-{policy}.log",
            cache_implementation=args.cache_implementation,
            eviction_receipt=args.out.parent / f"{args.out.stem}-{policy}-evictions.jsonl",
            match_receipt=args.out.parent / f"{args.out.stem}-{policy}-matches.jsonl",
            profile_root=args.out.parent / f"{args.out.stem}-profiles",
        )

    payload = {
        "schema_version": "routeinfra.sglang-cache-policy-witness.v1",
        "experiment": "synthetic-small-context-cache-pressure",
        "engine": {"name": "sglang", "version": getattr(sglang, "__version__", "unknown")},
        "device": {
            "name": gpu.name,
            "compute_capability": [gpu.major, gpu.minor],
            "total_memory_bytes": gpu.total_memory,
        },
        "model": {
            "identity": "local-checkpoint",
            "config_sha256": hashlib.sha256(
                (model / "config.json").read_bytes()
            ).hexdigest(),
        },
        "protocol": {
            "policy_runs": ["lru", "lfu"],
            "isolated_process_per_policy": True,
            "cache_implementation": args.cache_implementation,
            "hierarchical_cache_enabled": args.cache_implementation == "hiradix",
            "hicache_write_policy": (
                "write_through" if args.cache_implementation == "hiradix" else None
            ),
            "max_total_tokens": 512,
            "prompt_tokens": PROMPT_TOKENS,
            "request_order": list(ORDER),
            "synthetic_token_ids_emitted": False,
            "raw_prompt_emitted": False,
        },
        "observations": observations,
        "audit": summarize(observations),
        "inferential_limits": {
            "freeinference_trace_replayed": False,
            "public_trace_capacity_prediction_validated": False,
            "internal_radix_eviction_count_observed": bool(
                observations["lru"].get("evictions")
                and observations["lfu"].get("evictions")
            ),
            "device_host_match_split_observed": bool(
                observations["lru"].get("matches")
                and observations["lfu"].get("matches")
            ),
            "h2d_transfer_profiled": args.cache_implementation == "hiradix",
            "latency_or_profit_claimed": False,
        },
    }
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload["audit"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
