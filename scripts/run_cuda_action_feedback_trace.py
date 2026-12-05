#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prospective paired Flash orchestration replay; no live serving mutation."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
import urllib.request

from run_cuda_action_shape_dispatch import _assert_close, _reference, _write_json


# Family is the split/analysis unit, not requests, seeds, or the two siblings.
FAMILIES = ((164, 196, 228, 260, 64), (172, 204, 236, 268, 96),
            (180, 212, 244, 276, 128), (188, 220, 252, 284, 8))
ACTIONS = {"eager": None, "early": 2, "late": 8}
TTL_SLOTS = 2
ARRIVAL_S = 0.001
P99_SLO_S = 0.020
EXTRA_PEAK_BYTES = 16 * 1024**2
REUSES = 100
BUDGET_S = 30.0
MODEL = "qwen2.5-coder:3b"
TOKEN_TOLERANCE = 2


def trace(family, pattern):
    *shapes, repeats = FAMILIES[family]
    if pattern == "clustered":
        return [s for s in shapes for _ in range(repeats)]
    if pattern == "spread":
        return shapes * repeats
    raise ValueError(pattern)


class Residency:
    """One graph; expiry on exogenous arrival slots, not GPU completion."""

    def __init__(self, action):
        self.threshold = ACTIONS[action]
        self.resident = None
        self.last = -1
        self.recent = {}

    def step(self, slot, shape):
        expired = self.resident is not None and slot - self.last > TTL_SLOTS
        if expired:
            self.resident = None
        previous, count = self.recent.get(shape, (-TTL_SLOTS - 1, 0))
        count = count + 1 if slot - previous <= TTL_SLOTS else 1
        self.recent[shape] = slot, count
        if self.resident == shape:
            self.last = slot
            return "replay", expired
        if self.resident is None and self.threshold is not None and count >= self.threshold:
            self.resident, self.last = shape, slot
            return "capture", expired
        return "eager", expired


def worker(family, pattern, seed, action, *, sequence=None):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention as sdpa

    torch.backends.cuda.matmul.allow_tf32 = False
    sequence = trace(family, pattern) if sequence is None else sequence
    inputs = {}
    for shape in sorted(set(sequence)):
        g = torch.Generator(device="cuda").manual_seed(seed * 1009 + shape)
        inputs[shape] = tuple(torch.randn(
            (1, 8, shape, 64), generator=g, device="cuda", dtype=torch.float16
        ) for _ in range(3))
    refs = {shape: _reference(qkv) for shape, qkv in inputs.items()}
    # Verify a different tensor set on the same captured buffers to catch stale
    # input binding. Kept off the measured request path.
    alternates = {s: tuple(-x for x in qkv) for s, qkv in inputs.items()}
    alternate_refs = {s: _reference(qkv) for s, qkv in alternates.items()}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        with torch.cuda.stream(stream):
            for shape, qkv in inputs.items():
                for _ in range(8):
                    output = sdpa(*qkv, is_causal=True)
                _assert_close(output, refs[shape])
        del output
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        residency = Residency(action)
        graph = static = output = None
        rows = []
        finish = 0.0
        for slot, shape in enumerate(sequence):
            start = time.perf_counter()
            path, expired = residency.step(slot, shape)
            if expired:
                graph = static = output = None
            qkv = inputs[shape]
            if path == "capture":
                static = tuple(x.clone() for x in qkv)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    output = sdpa(*static, is_causal=True)
            if path != "eager":
                if path == "replay":
                    for target, source in zip(static, qkv, strict=True):
                        target.copy_(source)
                graph.replay()
            else:
                eager_output = sdpa(*qkv, is_causal=True)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            arrival = slot * ARRIVAL_S
            finish = max(finish, arrival) + elapsed
            rows.append((path, elapsed, finish - arrival))
            if path == "capture":
                _assert_close(output, refs[shape])
                for target, source in zip(static, alternates[shape], strict=True):
                    target.copy_(source)
                graph.replay()
                _assert_close(output, alternate_refs[shape])
            else:
                _assert_close(output if path == "replay" else eager_output, refs[shape])
                if path == "eager":
                    del eager_output
    values = sorted(row[2] for row in rows)
    return {
        "family": family, "pattern": pattern, "seed": seed, "action": action,
        "counts": dict(Counter(row[0] for row in rows)),
        "service_s": sum(row[1] for row in rows),
        "capture_request_s": sum(row[1] for row in rows if row[0] == "capture"),
        "p99_s": values[math.ceil(0.99 * len(values)) - 1],
        "peak_extra_allocated_bytes": torch.cuda.max_memory_allocated() - baseline,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "correct": True, "rows": rows,
        "runtime": {"device": torch.cuda.get_device_name(), "torch": torch.__version__,
                    "cuda": torch.version.cuda},
    }


def gate(row):
    return (row.get("correct") is True and row["p99_s"] <= P99_SLO_S
            and row["peak_extra_allocated_bytes"] <= EXTRA_PEAK_BYTES)


def measure(out, stage, family, pattern, seed, action, timeout=120):
    file = out / f"{stage}-{family}-{pattern}-{action}.json"
    start = time.perf_counter()
    try:
        result = subprocess.run(
            [sys.executable, __file__, "--worker", str(family), pattern, str(seed), action],
            capture_output=True, text=True, timeout=timeout, check=False,
        )
        if result.returncode:
            row = {"correct": False, "error": result.stderr[-4000:]}
        else:
            row = json.loads(result.stdout)
    except (subprocess.TimeoutExpired, ValueError) as error:
        row = {"correct": False, "error": type(error).__name__}
    row.update(measure_wall_s=time.perf_counter() - start, action=action, stage=stage)
    _write_json(file, row)
    return row


FIELDS = {
    "bottleneck": ["reuse", "capture", "unknown"],
    "action": list(ACTIONS),
    "probe": ["none", "confirm"],
    "revise_if": ["fails_payback_or_gate", "passes_payback_and_gates"],
}


def ask(prompt, seed):
    start = time.perf_counter()
    body = {"model": MODEL, "prompt": prompt, "stream": False,
            "format": {"type": "object", "properties": {
                k: {"type": "string", "enum": v} for k, v in FIELDS.items()
            }, "required": list(FIELDS), "additionalProperties": False},
            "options": {"seed": seed, "temperature": 0, "num_predict": 128},
            "keep_alive": 0}
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate", json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    usage = {}
    try:
        with urllib.request.urlopen(request, timeout=30) as reply:
            result = json.load(reply)
        usage = {k: result.get(k) for k in
                 ("prompt_eval_count", "eval_count", "load_duration", "total_duration")}
        decision = json.loads(result["response"])
        if set(decision) != set(FIELDS) or any(decision[k] not in v for k, v in FIELDS.items()):
            raise ValueError("outside authorized fields or menu")
        if (decision["action"] == "eager") != (decision["probe"] == "none"):
            raise ValueError("continue requires independent confirmation; stop forbids it")
        if result.get("done_reason") != "stop":
            raise ValueError("incomplete proposal")
        return {"decision": decision, "wall_s": time.perf_counter() - start, **usage}
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"decision": None, "error": str(error),
                "wall_s": time.perf_counter() - start, **usage}


def feedback_text(parent, candidate):
    if not candidate.get("correct"):
        return "gate fail; savings +000000 us; replay 000; capture 000"
    saving = round((parent["service_s"] - candidate["service_s"]) * 1e6)
    status = "pass" if gate(candidate) else "fail"
    return (f"gate {status}; savings {saving:+07d} us; "
            f"replay {candidate['counts'].get('replay', 0):03d}; "
            f"capture {candidate['counts'].get('capture', 0):03d}")


def prompt_for(family, evidence, before, history):
    *shapes, n = FAMILIES[family]
    return (
        "Plan a single experiment for fixed causal FP16 Flash Attention. Reply only JSON. "
        "Same input shape histogram but request order is hidden; temporal locality is unknown. "
        f"Shapes {shapes}, each occurs {n} times. One graph slot expires after two idle slots. "
        f"Calibration measured payback margins in us per trace: {history}. "
        f"Horizon is {REUSES} independent lifecycles. Costs include capture inside trace and "
        "the separate confirmation subprocess (~several seconds) plus this planning call. "
        "Savings are eager minus early, so positive means early saved wall time in one trace. "
        "Actions: eager (retain parent; probe none), early (capture after 2 close requests; "
        "probe confirm), late (capture after 8; probe confirm). Each non-eager action needs "
        "fresh independent payback, correctness, p99 and memory checks; choose eager if "
        "projected savings cannot pay. The short probe tested early. "
        f"Prior decision: {before}. Evidence: {evidence}. "
        "Fields: bottleneck=reuse/capture/unknown, action=eager/early/late, "
        "probe=none/confirm, revise_if=fails_payback_or_gate/passes_payback_and_gates."
    )


def grade(row, parent, costs):
    """Only independent confirmation can authorize; scoring never authorizes."""
    spent = sum(costs)
    if not gate(parent) or not gate(row) or spent > BUDGET_S:
        return False
    return REUSES * (parent["service_s"] - row["service_s"]) > spent


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    protocol = {
        "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "gpu": subprocess.check_output(["nvidia-smi", "-L"], text=True).strip(),
        "families": FAMILIES, "calibration": [0], "evaluation": [1, 2, 3],
        "seeds": {"calibration": 1901, "probe": 5901, "confirmation": 7207, "score": 8807},
        "actions": ACTIONS, "ttl_slots": TTL_SLOTS, "arrival_s": ARRIVAL_S,
        "sla_p99_s": P99_SLO_S, "extra_peak_bytes": EXTRA_PEAK_BYTES,
        "horizon": REUSES, "budget_s": BUDGET_S, "model": MODEL,
        "prompt_token_tolerance": TOKEN_TOLERANCE,
        "cost_unit": "one-to-one same-GPU wall seconds, including process startup and Ollama load",
        "latency": "measured synchronized service, queue latency reconstructed with fixed logical arrivals",
        "analysis": "siblings paired; evaluate three held-out family clusters; no outcome-based exclusions",
    }
    _write_json(out / "protocol.json", protocol)
    cal = {}
    cal_costs = []
    for pattern in ("clustered", "spread"):
        e, c = [measure(out, "calibration", 0, pattern, 1901, a) for a in ("eager", "early")]
        cal_costs.append(e["measure_wall_s"] + c["measure_wall_s"])
        if gate(e) and gate(c):
            cal[pattern] = round((e["service_s"] - c["service_s"]) * 1e6)
    history = json.dumps(cal, sort_keys=True)
    decisions = []
    neutral = "gate none; savings +000000 us; replay 000; capture 000"
    for f in (1, 2, 3):
        # Identical parent view and prior across both sibling scenarios.
        prior = ask(prompt_for(f, neutral, "not yet submitted", history), 21 + f)
        for pattern in ("clustered", "spread"):
            print(f"planning family={f} pattern={pattern}", flush=True)
            before = (prior["decision"] or {}).get("action", "eager")
            e, c = [measure(out, "first", f, pattern, 5901, a) for a in ("eager", "early")]
            if not gate(e):
                raise RuntimeError("parent probe failed; inspect receipts before interpreting")
            evidence = feedback_text(e, c)
            prompts = {"feedback": prompt_for(f, evidence, before, history),
                       "blind": prompt_for(f, neutral, before, history)}
            order = ["feedback", "blind"]
            random.Random(f * 2 + (pattern == "spread")).shuffle(order)
            calls = {arm: ask(prompts[arm], 71 + f) for arm in order}
            tokens = [calls[arm].get("prompt_eval_count") for arm in order]
            matched = (all(isinstance(t, int) for t in tokens)
                       and abs(tokens[0] - tokens[1]) <= TOKEN_TOLERANCE)
            decisions.append({"family": f, "pattern": pattern, "pre_feedback": prior,
                              "prompts": prompts, "calls": calls, "call_order": order,
                              "token_matched": matched,
                              "first_cost_s": e["measure_wall_s"] + c["measure_wall_s"],
                              "amortized_calibration_cost_s": sum(cal_costs) / 6})
            _write_json(out / "frozen-decisions.json", decisions)

    evaluated = []
    for decision in decisions:
        f, pattern = decision["family"], decision["pattern"]
        print(f"confirming and scoring family={f} pattern={pattern}", flush=True)
        # Operational chooser sees design envelope, not measured probe or hidden trace.
        # The threshold comes only from the fixed budget and calibration.
        optimism = max([0, *cal.values()]) / 1e6 * FAMILIES[f][-1] / FAMILIES[0][-1]
        names = {"parent": "eager", "fixed_graph": "early",
                 "cost_aware_no_llm": "early" if optimism * REUSES > max(cal_costs) else "eager"}
        costs = dict.fromkeys(names, 0.0)
        for arm, call in decision["calls"].items():
            names[arm] = (call["decision"] or {}).get("action", "eager")
            costs[arm] = (decision["pre_feedback"]["wall_s"] +
                          decision["first_cost_s"] +
                          decision["amortized_calibration_cost_s"] + call["wall_s"])
        confirm = {}
        for arm, action in names.items():
            if action != "eager" and arm != "fixed_graph" and costs[arm] < BUDGET_S:
                # Per-arm confirmation, no free reuse of another arm's experiment.
                confirm[arm] = []
                remaining = BUDGET_S - costs[arm]
                for a in ("eager", action):
                    if remaining <= 0 or (confirm[arm] and not gate(confirm[arm][0])):
                        break
                    row = measure(out, f"confirm-{arm}", f, pattern, 7207, a,
                                  timeout=remaining)
                    confirm[arm].append(row)
                    remaining -= row["measure_wall_s"]
        approval = {}
        for arm, action in names.items():
            cost = costs[arm] + sum(row["measure_wall_s"] for row in confirm.get(arm, []))
            receipts = confirm.get(arm, [])
            deploy = (action if arm == "fixed_graph" or
                      (len(receipts) == 2 and grade(receipts[1], receipts[0], [cost]))
                      else "eager")
            approval[arm] = {"proposal": action, "approved": deploy, "charged_s": cost}
        _write_json(out / f"approval-{f}-{pattern}.json", approval)
        scored = {}
        actions = list(ACTIONS)
        random.Random(f + (pattern == "spread")).shuffle(actions)
        for action in actions:
            scored[action] = measure(out, "score", f, pattern, 8807, action)
        parent = scored["eager"]
        if not gate(parent):
            raise RuntimeError("scoring parent failed; inspect receipts before interpreting")
        results = {}
        for arm, plan in approval.items():
            cost, deploy = plan["charged_s"], plan["approved"]
            valid = gate(scored[deploy])
            # Gate failures are explicit, not offset by a faster average.
            gross = REUSES * (parent["service_s"] - scored[deploy]["service_s"]) if valid else 0
            results[arm] = {**plan, "gross_s": gross, "net_s": gross - cost, "gate_passed": valid,
                            "budget_breach": cost > BUDGET_S,
                            "first_payback_cost_s": cost if deploy != "eager" and valid
                            and gross > cost else None}
        evaluated.append({"family": f, "pattern": pattern, "arms": results,
                          "independent_delta_us": {
                              a: (parent["service_s"] - r["service_s"]) * 1e6
                              if gate(r) else None for a, r in scored.items()
                          }, "token_matched": decision["token_matched"]})
        _write_json(out / "evaluated.json", evaluated)
    summary = {
        "n_pairs": len(evaluated),
        "all_token_matched": all(x["token_matched"] for x in evaluated),
        "mean_net_s": {a: statistics.mean(x["arms"][a]["net_s"] for x in evaluated)
                       for a in evaluated[0]["arms"]},
        "family_feedback_minus_blind_s": {
            f: statistics.mean(x["arms"]["feedback"]["net_s"] - x["arms"]["blind"]["net_s"]
                               for x in evaluated if x["family"] == f)
            for f in (1, 2, 3)
        },
        "rows": evaluated,
    }
    _write_json(out / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", nargs=4)
    args = parser.parse_args()
    if args.worker:
        family, pattern, seed, action = args.worker
        print(json.dumps(worker(int(family), pattern, int(seed), action)))
    elif args.output:
        run(args.output.resolve())
    else:
        parser.error("--output is required")
