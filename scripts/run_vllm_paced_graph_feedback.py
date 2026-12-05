#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prospective, paced vLLM CUDA-Graph decision experiment.

The experiment compares a frozen deterministic decision rule with paired local
LLM decisions that either see or do not see the same measured probe receipt.
All serving measurements use independent vLLM processes and OpenAI-compatible
HTTP requests paced by an open-loop client.
"""

from __future__ import annotations

import argparse
import concurrent.futures
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import socket
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request


MODEL_DIR = Path(
    "/home/gbk/.cache/huggingface/hub/models--allenai--OLMo-2-0425-1B/"
    "snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf"
)
SERVED_MODEL = "routeinfra-olmo"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
LLM_MODEL = "qwen2.5-coder:3b"
FAMILY_TOKENS = (
    (16, 32, 48),       # calibration only
    (40, 72, 104),      # deterministic-tuner pilot only
    (56, 88, 120),      # untouched final holdouts
    (80, 112, 144),
)
RATES_RPS = (20, 80, 200)
PATTERNS = ("clustered", "spread")
REPEATS = 3
PROBE_PER_SHAPE = 3
CONFIRM_PER_SHAPE = 6
PROJECTED_LIFETIME_REQUESTS = 100_000
GPU_MEMORY_UTILIZATION = 0.55
MAX_SEQS = 16
MAX_BATCHED_TOKENS = 512
MAX_MODEL_LEN = 256
MAX_STARTUP_S = 240
REQUEST_TIMEOUT_S = 60
TOKEN_TOLERANCE = 2
SYSTEM = (
    "You are a cautious inference-runtime experiment planner. Choose only "
    "between eager and graph. A graph is worthwhile only if measured evidence "
    "supports a gated benefit over the declared reuse horizon. If evidence is "
    "withheld or uncertain, retain eager. Return only the required JSON."
)
DECISION_SCHEMA = {
    "type": "object",
    "properties": {"choice": {"type": "string", "enum": ["eager", "graph"]}},
    "required": ["choice"],
    "additionalProperties": False,
}


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def percentile(values: list[float], probability: float) -> float:
    if not values:
        return math.inf
    ordered = sorted(values)
    return ordered[max(0, math.ceil(probability * len(ordered)) - 1)]


def request_lengths(family: int, pattern: str, per_shape: int) -> list[int]:
    shapes = FAMILY_TOKENS[family]
    grouped = [shape for shape in shapes for _ in range(per_shape)]
    if pattern == "clustered":
        return grouped
    if pattern != "spread":
        raise ValueError(f"unknown pattern: {pattern}")
    return [shapes[index % len(shapes)] for index in range(len(grouped))]


def deterministic_choice(
    eager_probe: dict,
    graph_probe: dict,
    graph_setup_s: float,
    *,
    p99_slo_s: float,
    horizon_requests: int = PROJECTED_LIFETIME_REQUESTS,
) -> dict:
    """Frozen cost-aware rule; it never uses confirmation outcomes."""
    gate = (
        graph_probe.get("all_requests_ok") is True
        and graph_probe.get("graph_captured") is True
        and graph_probe.get("p99_s", math.inf) <= p99_slo_s
    )
    projected_net_s = (
        horizon_requests
        * (eager_probe["mean_s"] - graph_probe["mean_s"])
        - max(0.0, graph_setup_s)
    )
    choice = "graph" if gate and projected_net_s > 0 else "eager"
    return {
        "choice": choice,
        "gate_pass": gate,
        "projected_net_s": projected_net_s,
        "rule": "graph iff probe p99 passes frozen SLO and "
                "horizon*(eager_mean-graph_mean)-calibration_graph_setup>0",
    }


def make_prompt(tokenizer, target_tokens: int, nonce: str) -> str:
    text = f"request {nonce}"
    count = len(tokenizer.encode(text, add_special_tokens=False))
    if count > target_tokens:
        raise ValueError(f"nonce does not fit target token length {target_tokens}")
    while count < target_tokens:
        candidate = text + " x"
        next_count = len(tokenizer.encode(candidate, add_special_tokens=False))
        if next_count != count + 1:
            raise ValueError(
                f"single-token padding failed: {count} -> {next_count}"
            )
        text, count = candidate, next_count
    return text


def make_requests(tokenizer, task: dict, phase: str, repeat: int) -> list[dict]:
    count = PROBE_PER_SHAPE if phase == "probe" else CONFIRM_PER_SHAPE
    order = request_lengths(task["family"], task["pattern"], count)
    requests = []
    for index, target in enumerate(order):
        nonce = (
            f"r{repeat}f{task['family']}p{task['pattern_index']}"
            f"q{task['rate_index']}{phase[0]}n{index}"
        )
        prompt = make_prompt(tokenizer, target, nonce)
        requests.append({"target_tokens": target, "prompt": prompt,
                         "request_id": nonce})
    return requests


def _post_json(url: str, body: dict, timeout: float) -> tuple[dict, float]:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.load(response)
    return payload, time.perf_counter() - started


def _request_one(base_url: str, request: dict, due: float) -> dict:
    delay = due - time.perf_counter()
    if delay > 0:
        time.sleep(delay)
    send_time = time.perf_counter()
    body = {
        "model": SERVED_MODEL,
        "prompt": request["prompt"],
        "max_tokens": 1,
        "temperature": 0,
        "stream": False,
    }
    try:
        payload, _ = _post_json(
            f"{base_url}/v1/completions", body, REQUEST_TIMEOUT_S
        )
        finished = time.perf_counter()
        choice = payload.get("choices", [{}])[0]
        usage = payload.get("usage", {})
        return {
            "request_id": request["request_id"],
            "target_tokens": request["target_tokens"],
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "http_ok": True,
            "dispatch_lag_s": max(0.0, send_time - due),
            "response_scheduled_latency_s": finished - due,
            "response_client_latency_s": finished - send_time,
            "finish_reason": choice.get("finish_reason"),
        }
    except (OSError, TimeoutError, urllib.error.URLError,
            urllib.error.HTTPError, json.JSONDecodeError) as error:
        return {
            "request_id": request["request_id"],
            "target_tokens": request["target_tokens"],
            "http_ok": False,
            "dispatch_lag_s": max(0.0, send_time - due),
            "error": f"{type(error).__name__}: {error}",
        }


def paced_trial(base_url: str, requests: list[dict], rate_rps: int) -> dict:
    """Open-loop paced client; reports scheduled-arrival-to-response latency."""
    start = time.perf_counter() + 0.25
    wall_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, len(requests))
    ) as pool:
        futures = [
            pool.submit(_request_one, base_url, request,
                        start + index / rate_rps)
            for index, request in enumerate(requests)
        ]
        rows = [future.result() for future in futures]
    wall_s = time.perf_counter() - wall_start
    latencies = [row["response_scheduled_latency_s"]
                 for row in rows if row.get("http_ok")]
    dispatch = [row["dispatch_lag_s"] for row in rows]
    prompt_counts = [row["prompt_tokens"] for row in rows
                     if row.get("prompt_tokens") is not None]
    valid_tokens = all(
        row.get("prompt_tokens") == row["target_tokens"]
        and row.get("completion_tokens") == 1
        for row in rows if row.get("http_ok")
    )
    return {
        "request_count": len(requests),
        "success_count": sum(row.get("http_ok") is True for row in rows),
        "all_requests_ok": all(row.get("http_ok") is True for row in rows),
        "all_token_lengths_exact": valid_tokens,
        "mean_s": statistics.mean(latencies) if latencies else math.inf,
        "p50_s": percentile(latencies, 0.50),
        "p95_s": percentile(latencies, 0.95),
        "p99_s": percentile(latencies, 0.99),
        "max_s": max(latencies, default=math.inf),
        "max_dispatch_lag_s": max(dispatch, default=math.inf),
        "latency_samples_s": latencies,
        "prompt_tokens_observed": sorted(set(prompt_counts)),
        "trial_wall_s": wall_s,
        "requests_per_second": len(latencies) / wall_s if wall_s else 0.0,
        "requests": rows,
    }


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_ready(proc: subprocess.Popen, url: str, timeout_s: float) -> float:
    start = time.perf_counter()
    while time.perf_counter() - start < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited early with code {proc.returncode}")
        try:
            req = urllib.request.Request(f"{url}/health", method="GET")
            with urllib.request.urlopen(req, timeout=1.0) as response:
                if response.status == 200:
                    return time.perf_counter() - start
        except (OSError, urllib.error.URLError, TimeoutError):
            time.sleep(0.25)
    raise TimeoutError(f"vLLM health endpoint did not become ready at {url}")


def server_command(mode: str, port: int) -> list[str]:
    graph_mode = "FULL_AND_PIECEWISE" if mode == "graph" else "NONE"
    compilation = json.dumps({"level": 3, "cudagraph_mode": graph_mode})
    command = [
        "vllm", "serve", str(MODEL_DIR),
        "--host", "127.0.0.1", "--port", str(port),
        "--served-model-name", SERVED_MODEL,
        "--dtype", "half",
        "--max-model-len", str(MAX_MODEL_LEN),
        "--max-num-seqs", str(MAX_SEQS),
        "--max-num-batched-tokens", str(MAX_BATCHED_TOKENS),
        "--gpu-memory-utilization", str(GPU_MEMORY_UTILIZATION),
        "--no-enable-prefix-caching",
        "--compilation-config", compilation,
    ]
    return command


def graph_log_evidence(log_text: str) -> dict:
    lines = log_text.splitlines()
    capture_lines = [
        line.strip() for line in lines
        if re.search(r"Capturing CUDA graphs|Graph capturing finished", line,
                     flags=re.IGNORECASE)
    ]
    durations = []
    rounded_zero_capture = False
    for line in capture_lines:
        match = re.search(r"Graph capturing finished in ([0-9.]+) secs", line)
        if match:
            duration = float(match.group(1))
            durations.append(duration)
            rounded_zero_capture |= duration == 0.0
    config_lines = [
        line.strip() for line in lines
        if "cudagraph_mode" in line.lower() and "compilation_config" in line.lower()
    ]
    return {
        "capture_log_present": bool(capture_lines),
        "capture_lines": capture_lines,
        # vLLM prints whole seconds; charge the upper bound for a rounded zero.
        "capture_wall_s": sum(
            1.0 if duration == 0.0 else duration for duration in durations
        ),
        "capture_reported_s": sum(durations),
        "capture_zero_rounded": rounded_zero_capture,
        "config_lines": config_lines,
        "graph_captured": bool(capture_lines and durations),
    }


@contextmanager
def serving_process(out: Path, repeat: int, phase: str, mode: str):
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    log_path = out / f"vllm-r{repeat}-{phase}-{mode}.log"
    env = os.environ.copy()
    env.update({
        "VLLM_USE_V1": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    })
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            server_command(mode, port),
            cwd=out.parent.parent,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            text=True,
        )
        session = {
            "repeat": repeat,
            "phase": phase,
            "mode": mode,
            "port": port,
            "command": server_command(mode, port),
            "log_path": str(log_path),
            "ready_s": None,
            "warmup_s": None,
            "server_exit_code": None,
        }
        try:
            session["ready_s"] = wait_ready(proc, url, MAX_STARTUP_S)
            yield url, session
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=25)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait(timeout=10)
            session["server_exit_code"] = proc.returncode
    session["total_server_wall_s"] = time.perf_counter() - started
    session["log"] = graph_log_evidence(
        log_path.read_text(encoding="utf-8", errors="replace")
    )


def warmup_server(base_url: str, tokenizer, repeat: int, mode: str) -> dict:
    warm = []
    start = time.perf_counter()
    for index, target in enumerate((16, 32, 48, 32)):
        prompt = make_prompt(tokenizer, target, f"warm{repeat}{mode}{index}")
        result = paced_trial(base_url, [{
            "target_tokens": target, "prompt": prompt,
            "request_id": f"warm-{repeat}-{mode}-{index}",
        }], rate_rps=1000)
        warm.extend(result["requests"])
    return {
        "warmup_s": time.perf_counter() - start,
        "all_requests_ok": all(row.get("http_ok") for row in warm),
        "all_token_lengths_exact": all(
            row.get("prompt_tokens") == row.get("target_tokens") for row in warm
        ),
    }


def make_tasks(families: tuple[int, ...]) -> list[dict]:
    return [
        {
            "family": family,
            "rate_rps": rate,
            "rate_index": rate_index,
            "pattern": pattern,
            "pattern_index": pattern_index,
            "task_id": f"f{family}-r{rate}-{pattern}",
        }
        for family in families
        for rate_index, rate in enumerate(RATES_RPS)
        for pattern_index, pattern in enumerate(PATTERNS)
    ]


def _run_phase_server(
    out: Path,
    tokenizer,
    repeat: int,
    phase: str,
    mode: str,
    tasks: list[dict],
) -> tuple[dict, dict]:
    receipts = {}
    with serving_process(out, repeat, phase, mode) as opened:
        url, session = opened
        warm = warmup_server(url, tokenizer, repeat, mode)
        session["warmup_s"] = warm["warmup_s"]
        session["warmup_ok"] = warm["all_requests_ok"]
        session["warmup_token_lengths_exact"] = warm["all_token_lengths_exact"]
        order = list(tasks)
        random.Random(20261204 + repeat * 1009 + (mode == "graph") * 31
                      + (phase == "confirm") * 53).shuffle(order)
        for task in order:
            requests = make_requests(tokenizer, task, phase, repeat)
            receipt = paced_trial(url, requests, task["rate_rps"])
            receipt.update({
                **task,
                "phase": phase,
                "mode": mode,
                "repeat": repeat,
            })
            receipts[task["task_id"]] = receipt
            write_json(
                out / "raw" /
                f"{phase}-r{repeat}-{task['task_id']}-{mode}.json",
                receipt,
            )
    write_json(
        out / "servers" / f"{phase}-r{repeat}-{mode}.json",
        session,
    )
    return receipts, session


def _flatten(values: list[list[float]]) -> list[float]:
    return [value for group in values for value in group]


def summarize_repeat_pair(rows: list[dict]) -> dict:
    eager = [row["modes"]["eager"] for row in rows]
    graph = [row["modes"]["graph"] for row in rows]
    eager_lat = _flatten([r.get("latency_samples_s", []) for r in eager])
    graph_lat = _flatten([r.get("latency_samples_s", []) for r in graph])
    return {
        "n_trials": len(rows),
        "eager_mean_s": statistics.mean(r["mean_s"] for r in eager),
        "graph_mean_s": statistics.mean(r["mean_s"] for r in graph),
        "eager_p99_pooled_s": percentile(eager_lat, 0.99),
        "graph_p99_pooled_s": percentile(graph_lat, 0.99),
        "mean_paired_improvement_s": statistics.mean(
            r["mean_s"] - g["mean_s"]
            for r, g in zip(eager, graph, strict=True)
        ),
    }


def ollama_choice(prompt: str, seed: int) -> dict:
    body = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
        "format": DECISION_SCHEMA,
        "stream": False,
        "keep_alive": "30s",
        "options": {"seed": seed, "temperature": 0, "num_predict": 24},
    }
    started = time.perf_counter()
    try:
        response, _ = _post_json(OLLAMA_URL, body, timeout=90)
        wall_s = time.perf_counter() - started
        content = response["message"]["content"]
        decision = json.loads(content)
        if decision.get("choice") not in ("eager", "graph"):
            raise ValueError("choice outside authorized action menu")
        return {
            "choice": decision["choice"],
            "wall_s": wall_s,
            "prompt_eval_count": response.get("prompt_eval_count"),
            "eval_count": response.get("eval_count"),
            "total_duration_ns": response.get("total_duration"),
            "model": response.get("model"),
            "valid": True,
        }
    except (OSError, TimeoutError, urllib.error.URLError,
            urllib.error.HTTPError, json.JSONDecodeError, KeyError,
            TypeError, ValueError) as error:
        return {
            "choice": "eager",
            "wall_s": time.perf_counter() - started,
            "valid": False,
            "error": f"{type(error).__name__}: {error}",
        }


def _ms(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        digits = "000000000000"
    else:
        digits = f"{max(0, round(value * 1_000_000)):012d}"
    # Space-separating each digit prevents tokenizer-specific merges from
    # making the feedback and blind arms consume different prompt budgets.
    return " ".join(digits)


def decision_prompt(task: dict, probe: dict | None, graph_setup_s: float,
                    p99_slo_s: float) -> str:
    if probe is None:
        evidence = (
            f"eager_mean_us={_ms(0)}; eager_p99_us={_ms(0)}; "
            f"graph_mean_us={_ms(0)}; graph_p99_us={_ms(0)}; "
            f"graph_capture_us={_ms(0)}; receipt_observed=0"
        )
    else:
        evidence = (
            f"eager_mean_us={_ms(probe['eager']['mean_s'])}; "
            f"eager_p99_us={_ms(probe['eager']['p99_s'])}; "
            f"graph_mean_us={_ms(probe['graph']['mean_s'])}; "
            f"graph_p99_us={_ms(probe['graph']['p99_s'])}; "
            f"graph_capture_us={_ms(graph_setup_s)}; "
            f"receipt_observed="
            f"{1 if probe['graph']['graph_captured'] else 0}"
        )
    return (
        "Decide whether to keep the incumbent eager policy or deploy the "
        "vLLM full-CUDA-Graph policy for this workload state. "
        f"Prompt token lengths={FAMILY_TOKENS[task['family']]}; "
        f"open-loop arrival rate={task['rate_rps']} requests/s; "
        f"shape order={task['pattern']}; expected worker lifetime="
        f"{PROJECTED_LIFETIME_REQUESTS} requests; frozen p99 SLO="
        f"{_ms(p99_slo_s)} microseconds. "
        "A fresh independent confirmation will gate deployment. "
        "Probe receipt is encoded in fixed-width numeric fields; "
        "receipt_observed=0 means measurements were withheld, while 1 means "
        "probe measurements are shown. Use only the information in this prompt. "
        f"Probe: {evidence}. "
        "Return only JSON with choice=eager or graph."
    )


def build_decisions(
    tasks: list[dict],
    probe_pairs: dict,
    setup_cost_s: float,
    p99_slo_s: float,
) -> list[dict]:
    decisions = []
    for key, task in tasks_by_key(tasks).items():
        probe = probe_pairs[key]
        det = deterministic_choice(
            probe["eager"], probe["graph"], setup_cost_s,
            p99_slo_s=p99_slo_s,
        )
        order = ["blind", "feedback"]
        random.Random(721 + task["family"] * 101 + task["rate_rps"]
                      + task["pattern_index"]).shuffle(order)
        llm = {}
        for arm in order:
            prompt = decision_prompt(
                task, None if arm == "blind" else probe, setup_cost_s, p99_slo_s
            )
            llm[arm] = ollama_choice(
                prompt,
                seed=900_000 + task["family"] * 10_000
                + task["rate_rps"] * 10 + task["pattern_index"],
            )
        token_counts = {
            arm: llm[arm].get("prompt_eval_count") for arm in ("blind", "feedback")
        }
        token_delta = (
            abs(token_counts["blind"] - token_counts["feedback"])
            if all(type(v) is int for v in token_counts.values()) else None
        )
        decisions.append({
            **task,
            "deterministic": det,
            "llm": llm,
            "prompt_tokens": token_counts,
            "prompt_token_delta": token_delta,
            "prompt_token_match": token_delta is not None
            and token_delta <= TOKEN_TOLERANCE,
        })
        print(
            f"decision {task['task_id']}: det={det['choice']} "
            f"blind={llm['blind']['choice']} feedback={llm['feedback']['choice']} "
            f"tokens={token_counts}",
            flush=True,
        )
    return decisions


def tasks_by_key(tasks: list[dict]) -> dict[str, dict]:
    return {task["task_id"]: task for task in tasks}


def choose_slo(calibration_confirmations: list[dict]) -> float:
    latencies = _flatten([
        row["latency_samples_s"] for row in calibration_confirmations
        if row["mode"] == "eager"
    ])
    if not latencies:
        raise ValueError("cannot calibrate SLO without valid eager calibration")
    return max(0.25, percentile(latencies, 0.99) * 1.25)


def score_decisions(
    decisions: list[dict],
    confirmations: dict,
    probe_pairs: dict,
    p99_slo_s: float,
    setup_by_repeat: dict[int, float],
) -> dict:
    policies = ("no_probe", "deterministic", "blind", "feedback")
    rows = {policy: [] for policy in policies}
    for decision in decisions:
        key = decision["task_id"]
        repeat = decision["repeat"]
        eager = confirmations[(key, repeat)]["eager"]
        graph = confirmations[(key, repeat)]["graph"]
        candidate_probe = probe_pairs[(key, repeat)]
        choices = {
            "no_probe": "eager",
            "deterministic": decision["deterministic"]["choice"],
            "blind": decision["llm"]["blind"]["choice"],
            "feedback": decision["llm"]["feedback"]["choice"],
        }
        for policy, choice in choices.items():
            selected = eager if choice == "eager" else graph
            safe = (
                selected.get("all_requests_ok") is True
                and (choice == "eager" or selected.get("graph_captured") is True)
                and selected.get("p99_s", math.inf) <= p99_slo_s
                and selected.get("all_token_lengths_exact") is True
            )
            saving_per_request = eager["mean_s"] - selected["mean_s"]
            setup = setup_by_repeat[repeat] if choice == "graph" else 0.0
            projected_net = (
                saving_per_request * PROJECTED_LIFETIME_REQUESTS - setup
            ) if safe else 0.0
            probe_cost = candidate_probe["probe_cost_s"]
            confirmation_cost = candidate_probe["confirmation_cost_s"]
            llm_cost = (
                decision["llm"][policy]["wall_s"]
                if policy in ("blind", "feedback") else 0.0
            )
            rows[policy].append({
                "task_id": key,
                "family": decision["family"],
                "repeat": repeat,
                "choice": choice,
                "gate_pass": safe,
                "confirmed_mean_s": selected["mean_s"],
                "confirmed_p99_s": selected["p99_s"],
                "saving_per_request_s": saving_per_request,
                "projected_service_net_s": projected_net,
                "probe_cost_s": probe_cost,
                "confirmation_cost_s": confirmation_cost,
                "llm_cost_s": llm_cost,
                "decision_cost_s": probe_cost + confirmation_cost + llm_cost,
                "cost_adjusted_net_s": (
                    projected_net - probe_cost - confirmation_cost - llm_cost
                ),
            })
    summaries = {}
    for policy, values in rows.items():
        summaries[policy] = {
            "n_decisions": len(values),
            "graph_selected": sum(row["choice"] == "graph" for row in values),
            "gated_confirmations": sum(row["gate_pass"] for row in values),
            "profitable_graph_decisions": sum(
                row["choice"] == "graph"
                and row["gate_pass"]
                and row["saving_per_request_s"] > 0
                and row["projected_service_net_s"] > 0
                for row in values
            ),
            "false_graph_decisions": sum(
                row["choice"] == "graph"
                and (not row["gate_pass"] or row["saving_per_request_s"] <= 0
                     or row["projected_service_net_s"] <= 0)
                for row in values
            ),
            "missed_profitable_graph_opportunities": sum(
                row["choice"] == "eager"
                and confirmations[(row["task_id"], row["repeat"])]["graph"][
                    "all_requests_ok"
                ]
                and confirmations[(row["task_id"], row["repeat"])]["graph"][
                    "graph_captured"
                ]
                and confirmations[(row["task_id"], row["repeat"])]["graph"][
                    "p99_s"
                ] <= p99_slo_s
                and (
                    confirmations[(row["task_id"], row["repeat"])]["eager"][
                        "mean_s"
                    ]
                    - confirmations[(row["task_id"], row["repeat"])]["graph"][
                        "mean_s"
                    ]
                ) * PROJECTED_LIFETIME_REQUESTS
                > setup_by_repeat[row["repeat"]]
                for row in values
            ),
            "mean_projected_service_net_s": statistics.mean(
                row["projected_service_net_s"] for row in values
            ),
            "mean_probe_cost_s": statistics.mean(row["probe_cost_s"] for row in values),
            "mean_confirmation_cost_s": statistics.mean(
                row["confirmation_cost_s"] for row in values
            ),
            "mean_llm_cost_s": statistics.mean(row["llm_cost_s"] for row in values),
            "mean_cost_adjusted_net_s": statistics.mean(
                row["cost_adjusted_net_s"] for row in values
            ),
            "rows": values,
        }
    return summaries


def run(out: Path) -> None:
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"pinned local model is missing: {MODEL_DIR}")
    out.mkdir(parents=True, exist_ok=False)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR), local_files_only=True, trust_remote_code=False
    )
    all_tasks = make_tasks(tuple(range(len(FAMILY_TOKENS))))
    pilot_tasks = make_tasks((1,))
    holdout_tasks = make_tasks((2, 3))
    protocol = {
        "schema": "routeinfra.vllm-paced-graph-feedback.v1",
        "status": "prospective_confirmatory_candidate_study",
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "model": {
            "name": "allenai/OLMo-2-0425-1B",
            "revision": MODEL_DIR.name,
            "dtype": "float16",
            "served_model_name": SERVED_MODEL,
        },
        "runtime": {
            "vllm_version": subprocess.check_output(
                ["python", "-c", "import vllm; print(vllm.__version__)"],
                text=True,
            ).strip(),
            "gpu": subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,uuid,driver_version",
                 "--format=csv,noheader"], text=True
            ).strip(),
            "torch_version": subprocess.check_output(
                ["python", "-c", "import torch; print(torch.__version__)"],
                text=True,
            ).strip(),
        },
        "split": {
            "calibration_family": 0,
            "deterministic_tuner_pilot_family": 1,
            "final_heldout_families": [2, 3],
            "family_prompt_tokens": FAMILY_TOKENS,
            "heldout_unit": "whole prompt-length family",
        },
        "arrival_rates_rps": RATES_RPS,
        "patterns": PATTERNS,
        "repeats": REPEATS,
        "requests_per_shape": {
            "probe": PROBE_PER_SHAPE,
            "confirmation": CONFIRM_PER_SHAPE,
        },
        "server_comparison": {
            "eager": {"level": 3, "cudagraph_mode": "NONE"},
            "graph": {"level": 3, "cudagraph_mode": "FULL_AND_PIECEWISE"},
            "shared": {
                "dtype": "float16",
                "max_model_len": MAX_MODEL_LEN,
                "max_num_seqs": MAX_SEQS,
                "max_num_batched_tokens": MAX_BATCHED_TOKENS,
                "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
                "prefix_caching": False,
            },
            "intervention": "only CUDA Graph mode; no --enforce-eager",
        },
        "expected_lifetime_requests": PROJECTED_LIFETIME_REQUESTS,
        "decision_policy": (
            "On calibration family only, freeze p99 SLO at max(250ms, "
            "1.25*p99 pooled eager calibration confirmation). Freeze graph "
            "setup cost as median graph CUDA-capture wall. Validate the frozen "
            "deterministic tuner on pilot family 1 in independent processes; "
            "only if profitable and unprofitable/missed actions both occur, "
            "run the LLM comparison on untouched families 2-3."
        ),
        "primary_outcome": (
            "paired visible-vs-blind LLM difference in independently confirmed "
            "gated graph decisions and projected service net"
        ),
        "serving_latency": (
            "open-loop scheduled-arrival-to-HTTP-response on an actual vLLM "
            "OpenAI-compatible server; not CUDA-event proxy latency"
        ),
        "costs": (
            "report probe client wall and LLM decision wall separately; "
            "cost-adjusted net subtracts both 1:1 from projected service net"
        ),
        "no_plot": True,
    }
    write_json(out / "protocol.json", protocol)
    print(
        "Starting the prospective vLLM paced-queue experiment: same OLMo model "
        "and compile level, only CUDA Graph mode changes. Family 0 calibrates; "
        "family 1 validates the deterministic tuner; families 2-3 remain "
        "untouched for the LLM comparison.",
        flush=True,
    )

    tasks_by_rep = {
        repeat: [
            {**task, "repeat": repeat}
            for task in all_tasks
        ]
        for repeat in range(REPEATS)
    }
    probe_receipts: dict[tuple[str, int], dict] = {}
    probe_servers = {}
    calibration_probe_rows = []
    for repeat in range(REPEATS):
        ordered_modes = (
            ["eager", "graph"] if repeat % 2 == 0 else ["graph", "eager"]
        )
        task_order = list(tasks_by_rep[repeat])
        random.Random(610_000 + repeat).shuffle(task_order)
        for mode in ordered_modes:
            mode_receipts, server_info = _run_phase_server(
                out, tokenizer, repeat, "probe", mode, task_order
            )
            probe_servers[(repeat, mode)] = server_info
            for task in task_order:
                row = mode_receipts[task["task_id"]]
                probe_receipts[(task["task_id"], repeat, mode)] = row
                if task["family"] == 0:
                    calibration_probe_rows.append(row)
            print(
                f"probe server done repeat={repeat} mode={mode} "
                f"ready={server_info['ready_s']:.1f}s "
                f"graph_capture={server_info['log']['capture_wall_s']:.1f}s",
                flush=True,
            )

    # Calibration-only freezes the service p99 boundary and capture cost.
    calibration_confirmations = []
    confirmation_receipts: dict[tuple[str, int], dict] = {}
    confirmation_servers = {}
    # Run calibration confirmation before deriving its SLO; this data remains
    # sealed from the LLM prompts and is not part of held-out task outcomes.
    for repeat in range(REPEATS):
        ordered_modes = (
            ["graph", "eager"] if repeat % 2 == 0 else ["eager", "graph"]
        )
        calibration_tasks = [
            {**task, "repeat": repeat}
            for task in tasks_by_rep[repeat] if task["family"] == 0
        ]
        random.Random(820_000 + repeat).shuffle(calibration_tasks)
        for mode in ordered_modes:
            mode_receipts, server_info = _run_phase_server(
                out, tokenizer, repeat, "calibration-confirm", mode,
                calibration_tasks,
            )
            confirmation_servers[("calibration", repeat, mode)] = server_info
            for task in calibration_tasks:
                row = mode_receipts[task["task_id"]]
                if mode == "graph":
                    row["graph_captured"] = server_info["log"]["graph_captured"]
                calibration_confirmations.append(row)

    p99_slo_s = choose_slo(calibration_confirmations)
    calibration_capture_costs = [
        probe_servers[(repeat, "graph")]["log"]["capture_wall_s"]
        for repeat in range(REPEATS)
        if probe_servers[(repeat, "graph")]["log"]["graph_captured"]
    ]
    if len(calibration_capture_costs) != REPEATS:
        raise RuntimeError(
            "Graph capture was not evidenced in every calibration server; "
            "stop before making held-out decisions."
        )
    setup_cost_s = statistics.median(calibration_capture_costs)
    protocol["frozen_calibration"] = {
        "p99_slo_s": p99_slo_s,
        "graph_capture_cost_s_median": setup_cost_s,
        "graph_capture_costs_s": calibration_capture_costs,
        "n_calibration_confirmations": len(calibration_confirmations),
        "no_heldout_used": True,
    }
    write_json(out / "protocol.json", protocol)
    print(
        f"Frozen from calibration only: p99_slo={p99_slo_s * 1000:.1f}ms, "
        f"Graph capture cost={setup_cost_s:.1f}s",
        flush=True,
    )

    grouped_probe = {}
    for task in pilot_tasks + holdout_tasks:
        for repeat in range(REPEATS):
            key = (task["task_id"], repeat)
            grouped_probe[key] = {
                mode: probe_receipts[(task["task_id"], repeat, mode)]
                for mode in ("eager", "graph")
            }
            grouped_probe[key]["graph"]["graph_captured"] = (
                probe_servers[(repeat, "graph")]["log"]["graph_captured"]
            )
            grouped_probe[key]["graph"]["graph_capture_s"] = (
                probe_servers[(repeat, "graph")]["log"]["capture_wall_s"]
            )
            probe_server_overhead = sum(
                probe_servers[(repeat, mode)]["ready_s"]
                + probe_servers[(repeat, mode)]["warmup_s"]
                for mode in ("eager", "graph")
            ) / len(tasks_by_rep[repeat])
            grouped_probe[key]["probe_cost_s"] = (
                grouped_probe[key]["eager"]["trial_wall_s"]
                + grouped_probe[key]["graph"]["trial_wall_s"]
                + probe_server_overhead
            )

    # First test the frozen deterministic tuner on a separate family. Do not
    # spend LLM calls unless independent confirmation shows a real decision
    # boundary: at least one profitable and one non-profitable Graph state.
    pilot_by_rep = {
        repeat: [{**task, "repeat": repeat} for task in pilot_tasks]
        for repeat in range(REPEATS)
    }
    pilot_confirmation_receipts = {}
    for repeat in range(REPEATS):
        modes = ["graph", "eager"] if repeat % 2 == 0 else ["eager", "graph"]
        tasks = list(pilot_by_rep[repeat])
        random.Random(820_000 + repeat).shuffle(tasks)
        for mode in modes:
            mode_receipts, server_info = _run_phase_server(
                out, tokenizer, repeat, "pilot-confirm", mode, tasks
            )
            confirmation_servers[("pilot", repeat, mode)] = server_info
            for task in tasks:
                row = mode_receipts[task["task_id"]]
                if mode == "graph":
                    row["graph_captured"] = server_info["log"]["graph_captured"]
                pilot_confirmation_receipts[(task["task_id"], repeat, mode)] = row
            print(
                f"pilot confirmation server done repeat={repeat} mode={mode} "
                f"ready={server_info['ready_s']:.1f}s "
                f"capture={server_info['log']['capture_wall_s']:.1f}s",
                flush=True,
            )

    pilot_rows = []
    for task in pilot_tasks:
        for repeat in range(REPEATS):
            key = (task["task_id"], repeat)
            eager = pilot_confirmation_receipts[(task["task_id"], repeat, "eager")]
            graph = pilot_confirmation_receipts[(task["task_id"], repeat, "graph")]
            det = deterministic_choice(
                grouped_probe[key]["eager"], grouped_probe[key]["graph"],
                setup_cost_s, p99_slo_s=p99_slo_s,
            )
            graph_safe = (
                graph["all_requests_ok"]
                and graph["all_token_lengths_exact"]
                and graph["graph_captured"]
                and graph["p99_s"] <= p99_slo_s
            )
            setup = confirmation_servers[("pilot", repeat, "graph")][
                "log"
            ]["capture_wall_s"]
            net = (eager["mean_s"] - graph["mean_s"]) * (
                PROJECTED_LIFETIME_REQUESTS
            ) - setup
            pilot_rows.append({
                "task_id": task["task_id"],
                "repeat": repeat,
                "deterministic_choice": det["choice"],
                "graph_safe": graph_safe,
                "confirmed_graph_net_s": net if graph_safe else 0.0,
                "graph_profitable": graph_safe and net > 0.0,
                "deterministic_choice_correct": (
                    det["choice"] == "graph"
                ) == (graph_safe and net > 0.0),
            })
    profitable_states = {
        row["task_id"] for row in pilot_rows if row["graph_profitable"]
    }
    unprofitable_states = {
        row["task_id"] for row in pilot_rows if not row["graph_profitable"]
    }
    pilot_passed = bool(profitable_states and unprofitable_states)
    pilot_summary = {
        "status": "passed" if pilot_passed else "failed_no_discriminative_action_set",
        "n_paired_states": len(pilot_rows),
        "deterministic_correct": sum(
            row["deterministic_choice_correct"] for row in pilot_rows
        ),
        "deterministic_false_graph": sum(
            row["deterministic_choice"] == "graph"
            and not row["graph_profitable"] for row in pilot_rows
        ),
        "deterministic_missed_profitable": sum(
            row["deterministic_choice"] == "eager"
            and row["graph_profitable"] for row in pilot_rows
        ),
        "profitable_task_states": sorted(profitable_states),
        "nonprofitable_or_unsafe_task_states": sorted(unprofitable_states),
        "rows": pilot_rows,
    }
    write_json(out / "deterministic-pilot.json", pilot_summary)
    print(
        f"deterministic tuner pilot: {pilot_summary['status']}; "
        f"profitable_states={len(profitable_states)}, "
        f"nonprofitable_states={len(unprofitable_states)}",
        flush=True,
    )
    if not pilot_passed:
        summary = {
            "status": "stopped_after_deterministic_pilot",
            "pilot": pilot_summary,
            "reason": (
                "Independent pilot did not establish both profitable and "
                "non-profitable Graph actions; LLM comparison was not run."
            ),
            "frozen_p99_slo_s": p99_slo_s,
        }
        write_json(out / "summary.json", summary)
        return

    # Ask the model only after all probe receipts are frozen and before
    # launching independent held-out confirmation processes.
    decision_rows = []
    for repeat in range(REPEATS):
        for task in holdout_tasks:
            key = (task["task_id"], repeat)
            task_with_repeat = {**task, "repeat": repeat}
            probe = grouped_probe[key]
            det = deterministic_choice(
                probe["eager"], probe["graph"], setup_cost_s,
                p99_slo_s=p99_slo_s,
            )
            order = ["blind", "feedback"]
            random.Random(721 + task["family"] * 101 + task["rate_rps"]
                          + task["pattern_index"] + repeat * 17).shuffle(order)
            llm = {}
            for arm in order:
                prompt = decision_prompt(
                    task, None if arm == "blind" else probe, setup_cost_s,
                    p99_slo_s,
                )
                llm[arm] = ollama_choice(
                    prompt,
                    seed=900_000 + task["family"] * 10_000
                    + task["rate_rps"] * 10 + task["pattern_index"] + repeat,
                )
            counts = {
                arm: llm[arm].get("prompt_eval_count")
                for arm in ("blind", "feedback")
            }
            delta = (
                abs(counts["blind"] - counts["feedback"])
                if all(type(value) is int for value in counts.values()) else None
            )
            decision = {
                **task_with_repeat,
                "deterministic": det,
                "llm": llm,
                "prompt_tokens": counts,
                "prompt_token_delta": delta,
                "prompt_token_match": delta is not None
                and delta <= TOKEN_TOLERANCE,
            }
            decision_rows.append(decision)
            write_json(
                out / "decisions" /
                f"r{repeat}-{task['task_id']}.json",
                decision,
            )
            print(
                f"decision {task['task_id']} rep={repeat}: "
                f"det={det['choice']} blind={llm['blind']['choice']} "
                f"feedback={llm['feedback']['choice']} tokens={counts}",
                flush=True,
            )

    # Independent confirmation in fresh server processes, with new prompts.
    holdout_by_rep = {
        repeat: [{**task, "repeat": repeat} for task in holdout_tasks]
        for repeat in range(REPEATS)
    }
    for repeat in range(REPEATS):
        ordered_modes = (
            ["eager", "graph"] if repeat % 2 == 0 else ["graph", "eager"]
        )
        task_order = list(holdout_by_rep[repeat])
        random.Random(990_000 + repeat).shuffle(task_order)
        for mode in ordered_modes:
            mode_receipts, server_info = _run_phase_server(
                out, tokenizer, repeat, "confirm", mode, task_order
            )
            confirmation_servers[("holdout", repeat, mode)] = server_info
            for task in task_order:
                row = mode_receipts[task["task_id"]]
                if mode == "graph":
                    row["graph_captured"] = server_info["log"]["graph_captured"]
                confirmation_receipts[(task["task_id"], repeat, mode)] = row
            print(
                f"confirmation server done repeat={repeat} mode={mode} "
                f"ready={server_info['ready_s']:.1f}s "
                f"graph_capture={server_info['log']['capture_wall_s']:.1f}s",
                flush=True,
            )

    # Charge final confirmation plus the pilot evidence needed to justify
    # running the LLM study, amortized over final held-out task states.
    for task in holdout_tasks:
        for repeat in range(REPEATS):
            key = (task["task_id"], repeat)
            final_server_overhead = sum(
                confirmation_servers[("holdout", repeat, mode)]["ready_s"]
                + confirmation_servers[("holdout", repeat, mode)]["warmup_s"]
                for mode in ("eager", "graph")
            ) / len(holdout_tasks)
            pilot_server_overhead = sum(
                confirmation_servers[("pilot", repeat, mode)]["ready_s"]
                + confirmation_servers[("pilot", repeat, mode)]["warmup_s"]
                for mode in ("eager", "graph")
            ) / len(holdout_tasks)
            pilot_trial_cost = sum(
                pilot_confirmation_receipts[(pilot_task["task_id"], repeat, mode)][
                    "trial_wall_s"
                ]
                for pilot_task in pilot_tasks
                for mode in ("eager", "graph")
            ) / len(holdout_tasks)
            grouped_probe[key]["confirmation_cost_s"] = (
                confirmation_receipts[(task["task_id"], repeat, "eager")][
                    "trial_wall_s"
                ]
                + confirmation_receipts[(task["task_id"], repeat, "graph")][
                    "trial_wall_s"
                ]
                + final_server_overhead + pilot_server_overhead + pilot_trial_cost
            )

    confirmations_for_scoring = {}
    for task in holdout_tasks:
        for repeat in range(REPEATS):
            key = (task["task_id"], repeat)
            confirmations_for_scoring[key] = {
                mode: confirmation_receipts[(task["task_id"], repeat, mode)]
                for mode in ("eager", "graph")
            }
    setup_by_repeat = {
        repeat: confirmation_servers[("holdout", repeat, "graph")]["log"][
            "capture_wall_s"
        ]
        for repeat in range(REPEATS)
    }
    scored = score_decisions(
        decision_rows, confirmations_for_scoring, grouped_probe,
        p99_slo_s, setup_by_repeat,
    )
    token_matches = sum(row["prompt_token_match"] for row in decision_rows)
    summary = {
        "status": "complete",
        "deterministic_tuner_pilot": pilot_summary,
        "n_holdout_families": len({task["family"] for task in holdout_tasks}),
        "n_holdout_scenarios": len(holdout_tasks),
        "n_paired_decisions": len(decision_rows),
        "prompt_token_matched_pairs": token_matches,
        "prompt_token_match_rate": token_matches / len(decision_rows),
        "frozen_p99_slo_s": p99_slo_s,
        "calibration_graph_setup_s": setup_cost_s,
        "confirmation_graph_capture_s_by_repeat": setup_by_repeat,
        "policy_results": scored,
        "feedback_vs_blind": {
            "action_changed_count": sum(
                row["llm"]["feedback"]["choice"]
                != row["llm"]["blind"]["choice"]
                for row in decision_rows
            ),
            "feedback_valid_count": sum(row["llm"]["feedback"]["valid"]
                                        for row in decision_rows),
            "blind_valid_count": sum(row["llm"]["blind"]["valid"]
                                     for row in decision_rows),
            "mean_feedback_minus_blind_projected_service_net_s": (
                statistics.mean(
                    f["projected_service_net_s"] - b["projected_service_net_s"]
                    for f, b in zip(
                        scored["feedback"]["rows"], scored["blind"]["rows"],
                        strict=True,
                    )
                )
            ),
            "mean_feedback_minus_blind_cost_adjusted_net_s": (
                statistics.mean(
                    f["cost_adjusted_net_s"] - b["cost_adjusted_net_s"]
                    for f, b in zip(
                        scored["feedback"]["rows"], scored["blind"]["rows"],
                        strict=True,
                    )
                )
            ),
        },
        "caveats": [
            "one GPU, one local OLMo checkpoint, one vLLM version",
            "open-loop localhost HTTP latency is real server queue latency, "
            "but not a multi-tenant production trace",
            "prompt-length families are synthetic and only three are held out",
            "LLM uses the same GPU but is called after probe servers stop; "
            "decision wall is reported and charged 1:1, energy is not measured",
            "request observations are nested within 18 workload states and "
            "must not be counted as independent statistical units",
        ],
    }
    write_json(out / "summary.json", summary)
    write_json(out / "decisions-all.json", decision_rows)
    write_json(out / "confirmation-index.json", [
        {"task_id": task_id, "repeat": repeat, **modes}
        for (task_id, repeat), modes in confirmations_for_scoring.items()
    ])
    print(json.dumps({
        "n_paired_decisions": summary["n_paired_decisions"],
        "token_matched": summary["prompt_token_matched_pairs"],
        "feedback_vs_blind": summary["feedback_vs_blind"],
        "policies": {
            policy: {
                key: value for key, value in result.items()
                if key != "rows"
            }
            for policy, result in scored.items()
        },
    }, indent=2, sort_keys=True), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.output.resolve())


if __name__ == "__main__":
    main()
