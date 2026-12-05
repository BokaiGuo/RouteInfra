#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run one complete, pinned MLCommons performance trajectory on a local endpoint."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import time
from urllib.parse import urlsplit

import yaml


REVISION = "b9b18d93902bc7caf415028cc4c6f14e7c206259"
TRACE_SHA = "b7da8c4ffbe1cabd79c4d8169e5201541e006364b4bfc016d01d893e20ee6f70"
CONFIG_SHA = "bc57fd5a6346f9856d4f9c1e13ddaa3b838b509e51960a2ff0c76c1fe20d777f"
TRAJECTORY = "pallets__flask-5014"
EXAMPLE = Path("examples/11_Edge_Agentic_Example")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def prepare(upstream, output, endpoint, model, timeout):
    url = urlsplit(endpoint)
    if (url.scheme != "http" or url.hostname not in {"127.0.0.1", "::1", "localhost"}
            or url.username is not None or url.path not in {"", "/"}
            or url.query or url.fragment):
        raise ValueError("use a local HTTP endpoint without a /v1 suffix")
    if timeout < 30:
        raise ValueError("timeout must be at least 30 seconds")
    source = (upstream / EXAMPLE / "agentic_coding_2.5h.jsonl").read_bytes()
    config_bytes = (upstream / EXAMPLE / "online_edge_full_run.yaml").read_bytes()
    if (sha256(source), sha256(config_bytes)) != (TRACE_SHA, CONFIG_SHA):
        raise ValueError("source trace or reference config differs from pinned bytes")
    selected = [(line, json.loads(line)) for line in source.splitlines(keepends=True)]
    selected = [(line, row) for line, row in selected
                if row["conversation_id"] == TRAJECTORY]
    roles = Counter(row["role"] for _, row in selected)
    if roles["assistant"] != 27 or not roles["tool"]:
        raise ValueError("unexpected trajectory structure")
    output.mkdir(parents=True, exist_ok=False)
    trace = output / "trajectory.jsonl"
    trace.write_bytes(b"".join(line for line, _ in selected))
    config = yaml.safe_load(config_bytes)
    config["name"] = "routeinfra-edge-agentic-smoke"
    config["datasets"] = [d for d in config["datasets"] if d["type"] == "performance"]
    dataset = config["datasets"][0]
    dataset["path"] = str(trace)
    dataset["agentic_inference"]["num_trajectories_to_issue"] = 1
    dataset["agentic_inference"]["inject_tool_delay"] = True
    config["model_params"]["name"] = model
    config["model_params"].pop("tokenizer_name")
    config["endpoint_config"]["endpoints"] = [endpoint.rstrip("/")]
    config["settings"]["timeouts"]["run_timeout_s"] = timeout
    config["report_dir"] = str(output / "report")
    config_path = output / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    protocol = {
        "kind": "noncompliant_single_trajectory_performance_smoke",
        "upstream_revision": REVISION,
        "original_trace_sha256": TRACE_SHA,
        "original_config_sha256": CONFIG_SHA,
        "replay_trace_sha256": sha256(trace.read_bytes()),
        "effective_config_sha256": sha256(config_path.read_bytes()),
        "trajectory": TRAJECTORY,
        "recorded_rows_by_role": dict(roles),
        "recorded_tool_delay_s": sum(row.get("delay_seconds", 0) for _, row in selected),
        "inject_tool_delay": True,
        "model_alias": model,
        "endpoint": endpoint,
        "timeout_s": timeout,
        "feedback_arms": [],
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    return config_path


def audit(output):
    def rows(path):
        return [json.loads(line) for line in path.read_text().splitlines()]

    trace = rows(output / "trajectory.jsonl")
    events = rows(output / "report/events.jsonl")
    summary = json.loads((output / "report/performance/result_summary.json").read_text())
    process = json.loads((output / "process.json").read_text())
    expected = [r for r in trace if r["role"] in {"user", "tool"}]
    issued = [r for r in events if r["event_type"] == "sample.issued"]
    completed = [r for r in events if r["event_type"] == "sample.complete"]

    def identity(records):
        return [(r["conversation_id"], r["turn"]) for r in records]

    order_ok = (identity(issued) == identity(completed) == identity(expected)
                and [r["sample_uuid"] for r in issued] ==
                [r["sample_uuid"] for r in completed]
                and len({r["sample_uuid"] for r in issued}) == len(expected))
    waits = [
        {"turn": request["turn"], "recorded_s": request.get("delay_seconds", 0),
         "observed_gap_s": (issue["timestamp_ns"] - previous["timestamp_ns"]) / 1e9}
        for request, issue, previous in zip(expected[1:], issued[1:], completed[:-1])
    ] if order_ok else []
    # This checks a lower bound only; scheduling overhead may extend a wait.
    timing_ok = order_ok and all(
        r["observed_gap_s"] >= max(0, r["recorded_s"] - 0.002) for r in waits
    )
    complete_ok = (process["exit_code"] == 0 and summary["complete"] is True
                   and summary["n_samples_succeeded"] == len(expected)
                   and summary["n_samples_failed"] == 0
                   and summary["n_samples_dropped"] == 0)
    usage_ok = order_ok and all(
        type(r["prompt_tokens"]) is int and r["prompt_tokens"] > 0
        and type(r["completion_tokens"]) is int and r["completion_tokens"] >= 0
        for r in completed
    )
    limit = yaml.safe_load((output / "config.yaml").read_text())["model_params"]["max_new_tokens"]
    over_limit = [r["turn"] for r in completed
                  if isinstance(r["completion_tokens"], int) and r["completion_tokens"] > limit]
    return {
        "turn_order_and_identity_ok": order_ok, "tool_wait_lower_bounds_ok": timing_ok,
        "completed_ok": complete_ok, "server_usage_present": usage_ok,
        "completion_limit": limit, "over_limit_turns": over_limit,
        "max_prompt_tokens": max((r["prompt_tokens"] or 0 for r in completed), default=0),
        "max_completion_tokens": max((r["completion_tokens"] or 0 for r in completed), default=0),
        "expected_turns": len(expected), "completed_turns": len(completed),
        "tool_waits": waits, "prompt_token_parity_verified": False,
        "request_event_gate_pass": complete_ok and order_ok and timing_ok and usage_ok and not over_limit,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--endpoint", default="http://127.0.0.1:11434")
    parser.add_argument("--model")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--timeout", type=int, default=240)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.audit_only:
        receipt = audit(output)
        (output / "audit.json").write_text(json.dumps(receipt, indent=2) + "\n")
        return 0 if receipt["request_event_gate_pass"] else 2
    if not (args.upstream and args.binary and args.model):
        parser.error("--upstream, --binary and --model are required to run")
    config = prepare(args.upstream.resolve(), output, args.endpoint, args.model, args.timeout)
    print("Checking one complete recorded trajectory; no MLPerf score or feedback claim.", flush=True)
    start = time.monotonic()
    with (output / "runner.log").open("w") as log:
        try:
            result = subprocess.run(
                [str(args.binary.resolve()), "benchmark", "from-config", "--config",
                 str(config), "--mode", "perf", "-v"],
                cwd=args.upstream.resolve(), stdout=log, stderr=subprocess.STDOUT,
                timeout=args.timeout + 30, check=False,
            )
            status = result.returncode
        except subprocess.TimeoutExpired:
            status = 124
    (output / "process.json").write_text(json.dumps({
        "exit_code": status, "wall_s": time.monotonic() - start,
        "replay_verified": None,  # Process success is not a trajectory fidelity check.
    }, indent=2) + "\n")
    if status != 0:
        return status
    receipt = audit(output)
    (output / "audit.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return 0 if receipt["request_event_gate_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
