#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare budget-aware discovery ordering on new causal SDPA queues."""
import argparse
from functools import partial
from pathlib import Path
import random
import statistics as stats
import subprocess

from audit_cuda_switch_support_shift import interval
from run_cuda_spend_frontier import reserve
from run_cuda_wall_budget_transfer import (
    FULL, _write_json, campaign, replay, saving, sha256_file,
)

CONFIGS = (("cudnn",), ("flash",))
SAVE = partial(saving, configs=CONFIGS)
CAL = (269, 463, 683, 907, 1139, 1367, 1609, 1847, 2087, 2323, 2557, 2797)
QUEUES = tuple(tuple(307 + 58 * q + 592 * k for k in range(4)) for q in range(8))
SEEDS = (44201, 44203, 44207)
REUSE = 160_000
BUDGETS = (.025, .04, .055, .075, .100, .140, .200)
ARMS = ("abstain", "fixed", "cheap_first", "receipt_rank", "stage_ev")
REPEATS = 20


def attention_inputs(n, seed):
    import torch

    generator = torch.Generator(device="cuda").manual_seed(seed)
    qkv = tuple(torch.randn((1, 8, n, 64), device="cuda", dtype=torch.float16,
                            generator=generator) for _ in range(3))
    q, k, v = (x.float() for x in qkv)
    mask = torch.ones((n, n), device="cuda", dtype=torch.bool).triu(1)
    ref = ((q @ k.transpose(-2, -1) * .125).masked_fill_(mask, float("-inf"))).softmax(-1) @ v
    return qkv, ref


def worker(n, seed, *, warm=False):
    """Allocate one workspace lazily; optionally prepare backend plans outside timing."""
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention as sdpa

    qkv = ref = None

    def sample(config, size):
        nonlocal qkv, ref
        if size != n:
            raise ValueError("workspace shape mismatch")
        if qkv is None:
            qkv, ref = attention_inputs(n, seed)
        backend = {("cudnn",): SDPBackend.CUDNN_ATTENTION, ("flash",): SDPBackend.FLASH_ATTENTION}[config]
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        with sdpa_kernel(backend):
            for _ in range(4):
                sdpa(*qkv, is_causal=True)
            start.record()
            for _ in range(REPEATS):
                output = sdpa(*qkv, is_causal=True)
            stop.record()
        stop.synchronize()
        torch.testing.assert_close(output.float(), ref, atol=.003, rtol=.003)
        return start.elapsed_time(stop) * 1000 / REPEATS

    if warm:
        for c in CONFIGS:
            sample(c, n)
    return sample


def measure(n, seed):
    sample = worker(n, seed, warm=True)
    a, b = (campaign(sample, *CONFIGS, n, 1, seed + offset) for offset in (0, 100_000))
    return {"short": {
        "wall_s": a["wall_s"] + b["wall_s"], "warm_pair_s": b["wall_s"],
        "samples": a["samples"] + [{**r, "pair": 1} for r in b["samples"]],
    }, "full": campaign(sample, *CONFIGS, n, FULL, seed + 200_000)}


def plan(cal, n):
    near = sorted(cal, key=lambda k: (abs(k - n), k))[:2]
    rows = [r for k in near for r in cal[k]]
    return {
        "size": n, "neighbors": near,
        "gain_us": stats.median(SAVE(r["full"]) for r in rows),
        **{f"{stage}_reserve_s": 1.25 * max(r[stage]["wall_s"] for r in rows)
           for stage in ("short", "full")},
        "scenarios": [{
            "short_s": r["short"]["wall_s"], "full_s": r["full"]["wall_s"],
            "warm_reserve_s": FULL * r["short"]["warm_pair_s"],
            "short_floor_s": SAVE(r["short"], 0) * REUSE / 1e6,
            "full_floor_s": SAVE(r["full"], 2) * REUSE / 1e6,
        } for r in rows],
    }


def stage_ev(p, remaining):
    """Estimate E[realizable gross - actual stage costs], including rejects."""
    if REUSE * p["gain_us"] / 1e6 <= reserve(p) or remaining < reserve(p):
        return float("-inf")
    gross = REUSE * p["gain_us"] / 1e6
    nets = []
    for r in p["scenarios"]:
        short, full = r["short_s"], r["full_s"]
        full_reserve = max(p["full_reserve_s"], r["warm_reserve_s"])
        net = -short
        if short + full_reserve <= remaining and r["short_floor_s"] > short + full_reserve:
            net -= full
            if short + full <= remaining and r["full_floor_s"] > short + full:
                net += gross
        nets.append(net)
    return stats.mean(nets)


def audit(trace, held):
    first = None
    net = 0.0
    for r in trace:
        fee = r["short_s"] + r["full_s"]
        gross = held[r["size"]] if r["switched"] else 0.0
        net += gross - fee
        if r["switched"] and gross > fee and first is None:
            first = r["cumulative_s"]
    return {"first_paying_debit_s": first, "net_s": net, "spent_s": trace[-1]["cumulative_s"],
            "switches": sum(r["switched"] for r in trace), "shorts": sum(r["bought"] for r in trace),
            "overrun_s": trace[-1]["overrun_s"]}


def choose_budget(cal):
    plans = {n: plan({k: v for k, v in cal.items() if k != n}, n) for n in cal}
    # Calibrate the cap from physical opportunities, separately from whether
    # the leave-one-out prior predicts those opportunities.
    hits = {}
    for budget in BUDGETS:
        hits[budget] = sum(
            (fee := r["short"]["wall_s"] + r["full"]["wall_s"]) <= budget
            and min(SAVE(r["held"]), SAVE(r["full"], 2)) * REUSE / 1e6 > fee
            for rows in cal.values() for r in rows)
    ceiling = hits[BUDGETS[-1]]
    if not ceiling:
        raise ValueError("no calibration opportunity at maximum cap")
    budget = next(b for b in BUDGETS if 2 * hits[b] >= ceiling)
    loo_hits = sum(audit(
        replay([plans[n]], {n: r}, "fixed", REUSE, budget, timing_saving=SAVE),
        {n: SAVE(r["held"]) * REUSE / 1e6},
    )["first_paying_debit_s"] is not None for n in cal for r in cal[n])
    return budget, hits, loo_hits


def summarize(rows, budget):
    summary = {}
    for arm in ARMS:
        selected = [r for r in rows if r["arm"] == arm]
        hits = [r["first_paying_debit_s"] for r in selected if r["first_paying_debit_s"] is not None]
        summary[arm] = {
            "hits": len(hits), "queues": len(selected),
            "median_hit_s": stats.median(hits) if hits else None,
            "mean_capped_debit_s": stats.mean(
                r["first_paying_debit_s"] if r["first_paying_debit_s"] is not None else budget for r in selected),
            **{f"mean_{k}": stats.mean(r[k] for r in selected) for k in ("net_s", "spent_s")},
            **{k: sum(r[k] for r in selected) for k in ("switches", "shorts", "overrun_s")},
        }
    differences = {}
    for arm in ("receipt_rank", "fixed", "cheap_first"):
        ds = []
        for q in range(len(QUEUES)):
            ds.append(1000 * (stats.mean(r["net_s"] for r in rows if r["queue"] == q and r["arm"] == "stage_ev")
                              - stats.mean(r["net_s"] for r in rows if r["queue"] == q and r["arm"] == arm)))
        rng = random.Random(44200)
        differences[arm] = {"mean_ms": stats.mean(ds), "queue_ms": ds,
                            "descriptive_bootstrap95_ms": interval(
                                [stats.mean(rng.choices(ds, k=len(ds))) for _ in range(20_000)])}
    return {"arms": summary, "stage_ev_net_differences": differences}


def run(out):
    import torch

    sizes = sum(QUEUES, ())
    if len(set(sizes + CAL)) != len(sizes + CAL):
        raise ValueError("duplicate shape or split overlap")
    out.mkdir(parents=True, exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,pci.bus_id", "--format=csv,noheader"], text=True
    ).strip()
    _write_json(out / "protocol.json", {
        "schema": "routeinfra.cuda-first-profit.v1", "gpu": gpu,
        "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "runner_sha256": sha256_file(Path(__file__)),
        "shared_replay_sha256": sha256_file(Path(replay.__code__.co_filename)),
        "operator": "causal forward SDPA fp16 batch=1 heads=8 head_dim=64",
        "configs": CONFIGS, "calibration": CAL, "reference": "explicit FP32, atol=rtol=.003, TF32 disabled",
        "kernel_repeats": REPEATS, "prefill_only": True, "startup_excluded": True,
        "test_sizes": sizes, "queues": QUEUES, "seeds": SEEDS, "reuse": REUSE, "budget_grid_s": BUDGETS,
        "arms": ARMS, "short_pairs": 2, "full_pairs": FULL,
        "budget_rule": "first cap reaching half maximum-cap physically profitable calibration confirmations",
        "backend_state": "both backends and workspace prewarmed per shape before charging measurement",
        "first_profit": "cumulative debit at first approved switch with independent gross > own two-stage fees",
        "cost": "all requested stage debits including overrun; no process startup or offline measurements",
    })

    def held(n, seed):
        return campaign(worker(n, n + seed + 900_000, warm=True), *CONFIGS, n, FULL, n + seed + 900_000)

    print("Split frozen; collecting stage and independent calibration outcomes.", flush=True)
    cal = {n: [] for n in CAL}
    jobs = [(n, seed) for n in CAL for seed in SEEDS]
    random.Random(44200).shuffle(jobs)
    for n, seed in jobs:
        cal[n].append({"seed": seed, **measure(n, n + seed), "held": held(n, seed)})
    _write_json(out / "calibration.json", cal)
    budget, hits, loo_hits = choose_budget(cal)
    plans = {n: plan(cal, n) for n in sizes}
    _write_json(out / "frozen_design.json", {"budget_s": budget, "calibration_hits": hits,
                                           "loo_hits_at_primary": loo_hits, "plans": plans})
    print(f"Primary cap {budget:.3f}s frozen (calibration hits: {hits}); collecting 32 new shapes.", flush=True)
    jobs = [(n, seed) for n in sizes for seed in SEEDS]
    random.Random(44202).shuffle(jobs)
    receipts = {(n, seed): measure(n, n + seed) for n, seed in jobs}
    _write_json(out / "receipts.json", [{"size": n, "seed": s, **r} for (n, s), r in receipts.items()])
    traces = [
        {"queue": q, "seed": seed, "arm": arm, "trace": replay(
            [plans[n] for n in queue], {n: receipts[n, seed] for n in queue}, arm, REUSE, budget,
            timing_saving=SAVE, priority=stage_ev if arm == "stage_ev" else None)}
        for q, queue in enumerate(QUEUES) for seed in SEEDS for arm in ARMS
    ]
    _write_json(out / "frozen_traces.json", traces)
    print("All policy decisions frozen; collecting independent evaluation timings.", flush=True)
    random.Random(44204).shuffle(jobs)
    holdout = {(n, seed): held(n, seed) for n, seed in jobs}
    _write_json(out / "holdout.json", [{"size": n, "seed": s, **r} for (n, s), r in holdout.items()])
    rows = [{**t, **audit(t["trace"], {n: SAVE(holdout[n, t["seed"]]) * REUSE / 1e6
                                      for n in QUEUES[t["queue"]]})} for t in traces]
    _write_json(out / "audit.json", rows)
    _write_json(out / "summary.json", summarize(rows, budget))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.output)
