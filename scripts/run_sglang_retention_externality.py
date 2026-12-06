#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fixed-pool HiCache victim-priority experiment, with competing-session costs."""

import argparse
import os
from pathlib import Path
from statistics import mean
from time import monotonic_ns
from urllib.request import urlopen

from run_sglang_cutover_cost import RESUME_SLO_MS, dump
from run_sglang_prepared_kv_dose import allocation
from run_sglang_prepared_residency import FLOOR_MS, JITTER_MS, ORDERS, SLOTS, cache_hit
from run_sglang_pressure_frontier import request_at
from run_sglang_priority_kv_mechanisms import LAUNCH, profile_coverage, run

LENGTHS = (1680, 1872)
SCENARIOS = {"victim_idle": 2, "victim_returns": 1}
PHASES = ("prime_target", "prime_peer", "pressure", "peer", "target")
TICKS = (0, 165, 330, 495, 660)
PRESSURE_LENGTH, MIN_READBACK_BYTES = 1152, 1024 * 1024
PROCESSES, BLOCKS, TAIL_MARGIN_MS = 3, 2, 5
MS = 1_000_000


class ProtectedPriority:
    def __init__(self, original, target):
        self.original, self.target = original, target

    def get_priority(self, node):
        branch = node
        while branch.parent is not None and branch.parent.parent is not None:
            branch = branch.parent
        tokens = branch.key.token_ids
        return bool(tokens and tokens[0] == self.target), self.original.get_priority(node)


def scheduler(*args):
    """Spawn-importable experiment hook. Host eviction and normal locks stay unchanged."""
    from sglang.srt.managers.scheduler import run_scheduler_process
    from sglang.srt.mem_cache.hiradix_cache import HiRadixCache

    selector = Path(os.environ["ROUTEINFRA_RESEARCH_RETENTION_SELECTOR"])
    evict = HiRadixCache.evict

    def device_evict(cache, num_tokens):
        target = int(selector.read_text())
        original = cache.eviction_strategy
        cache.eviction_strategy = ProtectedPriority(original, target)
        try:
            return evict(cache, num_tokens)
        finally:
            cache.eviction_strategy = original

    HiRadixCache.evict = device_evict
    return run_scheduler_process(*args)


def launch(selector):
    return LAUNCH.replace("from sglang.srt.entrypoints.http_server import launch_server",
        f"""import os
sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
os.environ["ROUTEINFRA_RESEARCH_RETENTION_SELECTOR"] = {str(selector)!r}
from run_sglang_retention_externality import scheduler
from sglang.srt.entrypoints import engine
engine.run_scheduler_process = scheduler
from sglang.srt.entrypoints.http_server import launch_server""")


def select(path, target):
    start = monotonic_ns()
    tmp = path.with_suffix(".pending")
    tmp.write_text(f"{target:06d}")
    tmp.replace(path)
    return (monotonic_ns() - start) / MS


def replay(port, length, scenario, arm, root, selector):
    with urlopen(f"http://127.0.0.1:{port}/flush_cache", timeout=10) as response:
        response.read()
    protected = root if arm == "gpu" else -1
    update_ms = select(selector, protected)
    anchor = monotonic_ns()
    steps = {}
    for name, tick, offset in zip(PHASES, TICKS, (0, 1, 2, SCENARIOS[scenario], 0), strict=True):
        due, token = anchor + tick * MS, root + offset
        n = step_length(length, scenario, name)
        steps[name] = request_at(port, token, n, due) | {"due_ns": due, "token": token, "length": n}
    return dict(arm=arm, steps=steps, update_ms=update_ms)


def step_length(length, scenario, phase):
    return PRESSURE_LENGTH if phase == "pressure" or (
        phase == "peer" and scenario == "victim_idle") else length


def collect(port, out, process, selector, *, profile=False):
    rows, windows = {}, {}
    for length in LENGTHS[::(-1 if process % 2 else 1)]:
        for scenario in list(SCENARIOS)[::(-1 if process % 2 else 1)]:
            for block in range(1 if profile else BLOCKS):
                order = ORDERS[(process + block) % 2]
                root = 56500 + 64 * process + 8 * block + 4 * LENGTHS.index(length)
                for i, arm in enumerate(order[:2] if profile else order):
                    key = f"{length}/{scenario}/{block}/{i}"
                    row = replay(port, length, scenario, arm, root, selector)
                    rows[key] = row
                    windows.update({f"{key}/{p}": row["steps"][p] for p in PHASES[2:]})
                    dump(out / "workflows.json", rows)
    if profile:
        dump(out / "requests.json", windows)
    return (rows, windows) if profile else rows


def profile_audit(rows, copies, coverage):
    evidence = {}
    for key, row in rows.items():
        length, scenario, *_ = key.split("/")
        for phase in PHASES[2:]:
            k = f"{key}/{phase}"
            should_read = ((phase == "target" and (row["arm"] == "host" or scenario == "victim_returns"))
                           or (phase == "peer" and scenario == "victim_returns" and row["arm"] == "gpu"))
            n = step_length(int(length), scenario, phase)
            evidence[k] = (should_read, phase == "pressure" or cache_hit(row["steps"][phase], n))
    return (bool(evidence) and copies.keys() == coverage.keys() == evidence.keys()
            and all(hit and coverage[k] > 0 and (copies[k]["bytes"] >= MIN_READBACK_BYTES) == read
                    for k, (read, hit) in evidence.items()))


def elapsed(row, phase, field="completed_ns"):
    r = row["steps"][phase]
    return (r[field] - r["due_ns"]) / MS


def total(row):
    return sum(elapsed(row, phase) for phase in PHASES[2:])


def audit_block(rows, length, scenario, order):
    if tuple(r["arm"] for r in rows) != order:
        raise ValueError("wrong arm order")
    arms = {arm: [r for r in rows if r["arm"] == arm] for arm in order}
    pairs = [(a, b) if a["arm"] == "host" else (b, a) for a, b in (rows[:2], rows[2:])]
    jitter = max(abs(r["submitted_ns"] - r["due_ns"]) / MS
                 for row in rows for r in row["steps"].values())
    parity = len({tuple((r["token"], r["length"], r["output_digest"]) for r in row["steps"].values())
                  for row in rows}) == 1
    valid = parity and jitter <= JITTER_MS and all(
        tuple(row["steps"]) == PHASES
        and all(row["steps"][a]["completed_ns"] <= row["steps"][b]["due_ns"]
                for a, b in zip(PHASES, PHASES[1:]))
        and all(0 <= elapsed(row, p, "first_ns") <= RESUME_SLO_MS for p in PHASES[2:])
        and all(cache_hit(row["steps"][p], step_length(length, scenario, p))
                for p in ("peer", "target")) for row in rows)
    return dict(valid=valid, jitter_ms=jitter,
        target_ms=[elapsed(h, "target") - elapsed(g, "target") for h, g in pairs],
        peer_penalty_ms=[elapsed(g, "peer") - elapsed(h, "peer") for h, g in pairs],
        net_ms=[total(h) - total(g) - g["update_ms"] for h, g in pairs],
        null_ms=[abs(total(a) - total(b)) for a, b in arms.values()],
        update_ms=[g["update_ms"] for _, g in pairs],
        background_ttft_ms={arm: {p: [elapsed(r, p, "first_ns") for r in arm_rows]
                                  for p in ("pressure", "peer")} for arm, arm_rows in arms.items()})


def assess(stages, witness):
    if len(stages) != PROCESSES:
        raise ValueError("incomplete process set")
    output = {}
    for length in LENGTHS:
        for scenario in SCENARIOS:
            blocks = []
            for process, rows in enumerate(stages):
                audits = [audit_block([rows[f"{length}/{scenario}/{b}/{i}"] for i in range(4)],
                                       length, scenario, ORDERS[(process + b) % 2]) for b in range(BLOCKS)]
                tails = {p: {arm: max(v for a in audits for v in a["background_ttft_ms"][arm][p])
                             for arm in ("host", "gpu")} for p in ("pressure", "peer")}
                blocks.append(dict(process=process, valid=all(a["valid"] for a in audits),
                    tail_ttft_ms=tails, **{k: mean(v for a in audits for v in a[k])
                    for k in ("target_ms", "peer_penalty_ms", "net_ms", "null_ms", "update_ms")},
                    audits=audits))
            floor = max(FLOOR_MS, *(b["null_ms"] for b in blocks))
            extra_peer_bytes = witness[f"{length}/{scenario}"]
            output[f"{length}/{scenario}"] = dict(floor_ms=floor, extra_peer_bytes=extra_peer_bytes,
                passed=extra_peer_bytes <= 0 and all(
                    b["valid"] and b["target_ms"] > FLOOR_MS and b["net_ms"] > floor
                    and all(t["gpu"] - t["host"] <= TAIL_MARGIN_MS for t in b["tail_ttft_ms"].values())
                    for b in blocks), processes=blocks)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--port", type=int, default=18909)
    args = p.parse_args()
    args.model = args.model.resolve(strict=True)
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True)
    args.ready_timeout, args.profile_seconds = 28, 34
    dump(args.out_dir / "protocol.json", dict(model=str(args.model), lengths=LENGTHS, scenarios=SCENARIOS,
        slots=SLOTS, phases=PHASES, ticks_ms=TICKS, processes=PROCESSES, blocks=BLOCKS, orders=ORDERS,
        pressure_length=PRESSURE_LENGTH, readback_window_bytes_min=MIN_READBACK_BYTES,
        witness="idle: retention avoids target read; returning victim: retention incurs peer and target reads",
        minimum_ms=FLOOR_MS, jitter_ms=JITTER_MS, ttft_slo_ms=RESUME_SLO_MS, tail_margin_ms=TAIL_MARGIN_MS,
        tail="sample maximum TTFT by background role within process",
        net="sum of release-to-completion for pressure, peer, and target, less full retain selector update",
        pass_rule="no additional profiled peer bytes, all process target means above minimum and net above same-arm floor, tails within margin"))
    print("Witness target eviction and competitor displacement before scoring", flush=True)
    selector = args.out_dir / "selector"
    select(selector, -1)
    path = args.out_dir / "profile"
    (rows, windows), copies = run(args, path, SLOTS, dtype="bfloat16", launch=launch(selector),
        extra_args=("--attention-backend", "flashinfer"),
        kv_collect=lambda port, dst: collect(port, dst, PROCESSES, selector, profile=True))
    coverage = profile_coverage(path / "cuda.sqlite", windows)
    verified = profile_audit(rows, copies, coverage)
    dump(args.out_dir / "mechanism.json", dict(verified=verified, coverage=coverage, copies=copies))
    if not verified:
        print("Victim profiles failed frozen mechanism gate; timing comparison withheld", flush=True)
        return
    witness = {}
    for length in LENGTHS:
        for scenario in SCENARIOS:
            group = {row["arm"]: count if count >= MIN_READBACK_BYTES else 0
                     for k, row in rows.items() if k.startswith(f"{length}/{scenario}/")
                     for count in (copies[f"{k}/peer"]["bytes"],)}
            witness[f"{length}/{scenario}"] = group["gpu"] - group["host"]
    studies, pools = [], []
    for process in range(PROCESSES):
        print(f"Run unprofiled process {process}", flush=True)
        path = args.out_dir / f"plain-{process}"
        select(selector, -1)
        rows, _ = run(args, path, SLOTS, dtype="bfloat16", launch=launch(selector), profile_kv=False,
            extra_args=("--attention-backend", "flashinfer"),
            kv_collect=lambda port, dst: collect(port, dst, process, selector))
        studies.append(rows)
        pools.append(allocation(path / "server.log"))
    dump(args.out_dir / "summary.json", dict(families=assess(studies, witness), gpu_pools=pools))


if __name__ == "__main__":
    main()
