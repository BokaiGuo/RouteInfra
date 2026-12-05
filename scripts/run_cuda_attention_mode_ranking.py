#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prospective, mode-bound CUDA attention ranking with first-capture accounting."""
import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path
import random
import statistics as stats
import subprocess
import sys
import time

from audit_cuda_switch_support_shift import interval
from run_cuda_attention_stability import C, F, MODES
from run_cuda_first_profit import REPEATS, REUSE, attention_inputs, audit
from run_cuda_wall_budget_transfer import FULL, _write_json, replay, saving, sha256_file

# Calibration and evaluation use fresh, interleaved lengths in the short
# regime where prior measurements showed both modes can have useful switches.
# The 805-945 calibration pilot did not support every stratum at 160k reuse.
# Freeze the previously studied 512k high-reuse regime for this evaluation.
REUSE = 512_000
CAL = (724, 734, 744, 754, 764, 774, 784, 794)
QUEUES = (
    (723, 726, 727, 728), (730, 732, 735, 736), (737, 738, 740, 741),
    (742, 743, 746, 747), (748, 750, 752, 753), (755, 756, 758, 759),
)
SEEDS = (48301, 48307, 48311)
CAL_SEEDS = (48201, 48207, 48211)
ARMS = ("abstain", "fixed", "cheap_first", "receipt_rank", "stage_ev")
SCOPES = ("eager", "graph_capture", "graph_resident")
CAPS = (.025, .035, .045, .055, .075, .100, .140, .200)


def configs(scope):
    # Fresh calibration at 465-605 showed cuDNN was the faster eager incumbent.
    # The eager challenge is therefore Flash -> cuDNN; graph uses the same
    # replacement. The earlier reversed eager direction is retained as a pilot.
    return ((F,), (C,))


def worker(out, phase):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention as sdpa

    torch.backends.cuda.matmul.allow_tf32 = False
    backend = {C: SDPBackend.CUDNN_ATTENTION, F: SDPBackend.FLASH_ATTENTION}
    jobs = [(n, s) for n in (CAL if phase == "calibration" else sum(QUEUES, ()))
            for s in (CAL_SEEDS if phase == "calibration" else SEEDS)]
    offset = {"calibration": 0, "search": 100_000, "holdout": 200_000}[phase]
    random.Random(48200 + offset).shuffle(jobs)
    # Exclude CUDA context initialization and library loading, not per-shape capture.
    torch.empty(1, device="cuda")
    rows = []
    for n, seed in jobs:
        qkv, ref = attention_inputs(n, seed + offset + n)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graphs, capture = {}, {}

        def check(x):
            torch.testing.assert_close(x.float(), ref, atol=.003, rtol=.003)

        def call(c):
            return sdpa(*qkv, is_causal=True)

        # Both backend plans and validation buffers warm before probe accounting.
        order = (C, F) if (n + seed + offset // 100_000) % 4 < 2 else (F, C)
        with torch.cuda.stream(stream):
            for c in order:
                with sdpa_kernel(backend[c]):
                    for _ in range(8):
                        check(call(c))
        stream.synchronize()
        for c in order:
            start = time.perf_counter()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream), sdpa_kernel(backend[c]):
                outputs = [call(c) for _ in range(REPEATS)]
            g.replay()
            torch.cuda.synchronize()
            check(outputs[-1])
            capture[c] = time.perf_counter() - start
            graphs[c] = g, outputs

        def campaign(mode, rounds, rng):
            rs = []
            start = time.perf_counter()
            orders = [(C, F), (F, C)] * (rounds // 2)
            rng.shuffle(orders)
            for i, pair in enumerate(orders):
                for c in pair:
                    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    if mode == "eager":
                        with sdpa_kernel(backend[c]):
                            for _ in range(4):
                                call(c)
                            a.record()
                            for _ in range(REPEATS):
                                output = call(c)
                            b.record()
                    else:
                        g, outputs = graphs[c]
                        g.replay()
                        a.record()
                        g.replay()
                        b.record()
                        output = outputs[-1]
                    b.synchronize()
                    check(output)
                    elapsed = 1000 * a.elapsed_time(b) / REPEATS
                    if not (0 < elapsed < float("inf")):
                        raise ValueError("invalid CUDA event timing")
                    rs.append({"pair": i, "size": n, "config": (c,), "us": elapsed, "correct": True})
            return {"wall_s": time.perf_counter() - start, "samples": rs}

        rng = random.Random(seed + n + offset)
        modes = list(MODES)
        rng.shuffle(modes)
        for mode in modes:
            record = {"size": n, "seed": seed, "mode": mode,
                      "capture_s": capture if mode == "graph" else {}}
            if phase == "holdout":
                record["held"] = campaign(mode, FULL, rng)
            else:
                record["short"] = campaign(mode, 2, rng)
                record["short"]["warm_pair_s"] = record["short"]["wall_s"] / 2
                record["full"] = campaign(mode, FULL, rng)
            rows.append(record)
    _write_json(out, {"gpu_uuid": str(torch.cuda.get_device_properties(0).uuid),
                      "torch": torch.__version__, "cuda": torch.version.cuda,
                      "cudnn": torch.backends.cudnn.version(), "rows": rows})


def mode_rows(data, scope):
    wanted = "eager" if scope == "eager" else "graph"
    rows = {}
    for r in data["rows"]:
        if r["mode"] != wanted:
            continue
        row = dict(r)
        if "short" in r:
            debit = r["capture_s"].get(C, 0) if scope == "graph_capture" else 0
            row["short"] = {**r["short"], "capture_debit_s": debit,
                            "wall_s": r["short"]["wall_s"] + debit}
        rows[r["size"], r["seed"]] = row
    return rows


def reserve(p):
    return p["short_reserve_s"] + p["full_reserve_s"]


def forecast(rows, n, saving_us):
    neighbors = sorted({k for k, _ in rows}, key=lambda k: (abs(k - n), k))[:2]
    local = [v for (k, _), v in rows.items() if k in neighbors]
    return {
        "size": n, "neighbors": neighbors,
        "gain_us": stats.median(saving_us(r["full"]) for r in local),
        **{stage + "_reserve_s": 1.25 * stats.median(r[stage]["wall_s"] for r in local)
           for stage in ("short", "full")},
        "scenarios": [
            [r["short"]["wall_s"], r["full"]["wall_s"], r["short"]["warm_pair_s"],
             REUSE * saving_us(r["short"], 0) / 1e6, REUSE * saving_us(r["full"], 2) / 1e6]
            for r in local
        ],
    }


def initially_eligible(p, cap):
    return reserve(p) <= cap and REUSE * p["gain_us"] / 1e6 > reserve(p)


def design(plans):
    # Each deployment stratum gets its own cap; capture costs differ materially.
    counts = {cap: {s: [sum(initially_eligible(p[n], cap) for n in q) for q in QUEUES]
                    for s, p in plans.items()} for cap in CAPS}
    caps = {
        scope: next((cap for cap, v in counts.items() if min(v[scope]) >= 2), None)
        for scope in plans
    }
    return caps, counts


def stage_ev(p, budget):
    if not initially_eligible(p, budget):
        return float("-inf")
    gross = REUSE * p["gain_us"] / 1e6
    felt = []
    for short, full, warm, low_short, low_full in p["scenarios"]:
        full_reserve = max(p["full_reserve_s"], FULL * warm)
        net = -short
        if short + full_reserve <= budget and low_short > short + full_reserve:
            net -= full
            if short + full <= budget and low_full > short + full:
                net += gross
        felt.append(net)
    return stats.mean(felt)


def summarize(rows, caps):
    out = {}
    for scope in SCOPES:
        scoped = [r for r in rows if r["scope"] == scope]
        arms = {}
        for a in ARMS:
            rr = [r for r in scoped if r["arm"] == a]
            hits = [r["first_paying_debit_s"] for r in rr if r["first_paying_debit_s"] is not None]
            arms[a] = {"hits": len(hits), "replays": len(rr), "median_hit_s": stats.median(hits) if hits else None,
                       "mean_cap_penalized_debit_s": stats.mean(r["first_paying_debit_s"]
                           if r["first_paying_debit_s"] is not None else caps[scope] for r in rr),
                       **{f"mean_{k}": stats.mean(r[k] for r in rr)
                          for k in ("spent_s", "net_s", "capture_s")},
                       "switches": sum(r["switches"] for r in rr),
                       "overrun_replays": sum(r["overrun_s"] > 0 for r in rr)}
        ds = {}
        for a in ("fixed", "cheap_first", "receipt_rank"):
            per_q = [1000 * (stats.mean(r["net_s"] for r in scoped if r["queue"] == q and r["arm"] == "stage_ev")
                             - stats.mean(r["net_s"] for r in scoped if r["queue"] == q and r["arm"] == a))
                     for q in range(len(QUEUES))]
            rng = random.Random(48201)
            ds[a] = {"mean_ms": stats.mean(per_q), "by_queue_ms": per_q,
                     "descriptive_bootstrap95_ms": interval(
                       [stats.mean(rng.choices(per_q, k=len(per_q))) for _ in range(10_000)])}
        out[scope] = {"arms": arms, "stage_ev_minus": ds,
                      "reasons": dict(Counter(r["reason"] for x in scoped if x["arm"] == "stage_ev"
                                              for r in x["trace"]))}
    return out


def factorial_audit(data):
    """Same-input backend × invocation-policy contrast, independent of routing."""
    by_key = {}
    for row in data["rows"]:
        by_key.setdefault((row["size"], row["seed"]), {})[row["mode"]] = row["held"]
    direct = partial(saving, configs=((C,), (F,)))
    per_shape = {}
    for (size, seed), modes in by_key.items():
        if set(modes) != {"eager", "graph"}:
            raise ValueError("missing cell in backend × invocation-policy block")
        per_shape.setdefault(size, {"eager_cudnn_minus_flash_us": [], "graph_cudnn_minus_flash_us": []})
        per_shape[size]["eager_cudnn_minus_flash_us"].append(direct(modes["eager"]))
        per_shape[size]["graph_cudnn_minus_flash_us"].append(direct(modes["graph"]))
    interactions = []
    cells = {"eager": [], "graph": []}
    shape_rows = []
    for size, values in sorted(per_shape.items()):
        eager = stats.median(values["eager_cudnn_minus_flash_us"])
        graph = stats.median(values["graph_cudnn_minus_flash_us"])
        cells["eager"].append(eager)
        cells["graph"].append(graph)
        interactions.append(eager - graph)
        shape_rows.append({"size": size, "eager_cudnn_minus_flash_us": eager,
                           "graph_cudnn_minus_flash_us": graph,
                           "difference_in_differences_us": eager - graph})
    rng = random.Random(90210)
    draws = [stats.mean(rng.choices(interactions, k=len(interactions)))
             for _ in range(20_000)]
    return {
        "estimand": "(eager cuDNN-minus-Flash latency) - (graph cuDNN-minus-Flash latency)",
        "same_qkv_across_modes": True, "shapes": len(shape_rows), "shape_rows": shape_rows,
        "mean_eager_cudnn_minus_flash_us": stats.mean(cells["eager"]),
        "mean_graph_cudnn_minus_flash_us": stats.mean(cells["graph"]),
        "mean_difference_in_differences_us": stats.mean(interactions),
        "descriptive_shape_bootstrap95_us": interval(draws),
        "interpretation_limit": "Graph and eager invocation policies also differ in host submission/batching; this is a workload-specific interaction, not an isolated launch-overhead causal effect.",
    }


def run(out):
    from run_cuda_first_profit import CAL as OLD_CAL, QUEUES as OLD_QUEUES
    from run_cuda_attention_stability import SIZES as STABILITY_SIZES

    sizes = sum(QUEUES, ())
    if len(set(sizes + CAL)) != len(sizes + CAL):
        raise ValueError("calibration/evaluation overlap")
    archived = set(OLD_CAL + sum(OLD_QUEUES, ()) + STABILITY_SIZES)
    for path in (Path(__file__).resolve().parents[1] / "benchmark_results").glob("cuda-*/protocol.json"):
        protocol = json.loads(path.read_text())
        for key in ("sizes", "test_sizes", "targets", "calibration", "target_sizes",
                    "holdout", "evaluation_sizes", "evaluation_shapes"):
            values = protocol.get(key)
            if isinstance(values, list):
                archived.update(x for x in values if type(x) is int)
            elif isinstance(values, dict):
                archived.update(x for x in values.values() if type(x) is int)
        for key in ("queues", "sizes_by_queue"):
            values = protocol.get(key)
            if isinstance(values, (list, tuple)):
                archived.update(x for row in values if isinstance(row, (list, tuple))
                                for x in row if type(x) is int)
    if set(sizes + CAL) & archived:
        raise ValueError(f"overlapping archived shapes: {sorted(set(sizes + CAL) & archived)}")
    out.mkdir(parents=True, exist_ok=False)
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"], text=True).strip()
    _write_json(out / "protocol.json", {
        "schema": "routeinfra.cuda-attention-mode-ranking.v1",
        "gpu": gpu, "runner_sha256": sha256_file(Path(__file__)),
        "replay_sha256": sha256_file(Path(replay.__code__.co_filename)),
        "calibration": CAL, "queues": QUEUES, "calibration_seeds": CAL_SEEDS, "evaluation_seeds": SEEDS,
        "pilot": "Earlier disjoint pilots: 250-344 and 465-605 informed eager incumbent orientation; 349-458 exposed that a pooled cap did not constrain eager/resident ranking; 805-945 showed 160k reuse did not support all strata, motivating this preselected 512k high-reuse horizon. Pilot rows are excluded from this evaluation.",
        "reuse": REUSE, "cap_grid_s": CAPS, "scopes": SCOPES, "configs": {s: configs(s) for s in SCOPES},
        "cap_rule": "smallest per-scope grid cap with two individually admissible switches in every queue; scopes are not pooled because acquisition costs differ",
        "capture": "fresh challenger capture, first replay and check charged at acquisition, incumbent resident",
        "graph_resident": "same physical receipts with capture uncharged and tariffs recalibrated",
        "setup": "inputs, FP32 reference, backend library/plan warmup excluded; not a full cold startup",
        "reference": "same explicit FP32 reference as stability experiment; rtol=atol=.003; TF32 disabled",
    })

    def collect(phase):
        print(f"Collecting {phase} in a fresh process", flush=True)
        path = out / f"{phase}.json"
        subprocess.run([sys.executable, __file__, "--child", phase, "--output", str(path)],
                       check=True, timeout=150)
        data = json.loads(path.read_text())
        if data["gpu_uuid"] not in gpu:
            raise ValueError("CUDA device does not match fingerprint")
        return data

    cal = collect("calibration")
    savers = {s: partial(saving, configs=configs(s)) for s in SCOPES}
    plans = {s: {n: forecast(mode_rows(cal, s), n, savers[s]) for n in sizes} for s in SCOPES}
    caps, counts = design(plans)
    _write_json(out / "frozen_design.json", {"cap_s_by_scope": caps, "counts": counts, "plans": plans})
    if any(cap is None for cap in caps.values()):
        print("Calibration gate failed; evaluation remains unmeasured.", flush=True)
        return
    print(f"Frozen per-scope caps (ms): { {s: 1000*c for s, c in caps.items()} }; "
          f"eligible choices: { {s: counts[c][s] for s, c in caps.items()} }", flush=True)
    search = collect("search")
    traces = []
    for scope in SCOPES:
        receipts = mode_rows(search, scope)
        for q, queue in enumerate(QUEUES):
            for seed in SEEDS:
                e = {n: receipts[n, seed] for n in queue}
                for a in ARMS:
                    tr = replay([plans[scope][n] for n in queue], e, a, REUSE, caps[scope],
                                timing_saving=savers[scope], priority=stage_ev if a == "stage_ev" else None,
                                stop_if_nonpositive=a == "stage_ev")
                    for r in tr:
                        r["capture_s"] = e[r["size"]]["short"]["capture_debit_s"] if r["bought"] else 0
                    traces.append({"queue": q, "seed": seed, "scope": scope, "arm": a, "trace": tr})
    _write_json(out / "frozen_traces.json", traces)
    hold = collect("holdout")
    rows = []
    for t in traces:
        scope = t["scope"]
        held = mode_rows(hold, scope)
        gross = {n: REUSE * savers[scope](held[n, t["seed"]]["held"]) / 1e6 for n in QUEUES[t["queue"]]}
        rows.append({**t, **audit(t["trace"], gross), "held_gross_s": gross,
                     "capture_s": sum(r["capture_s"] for r in t["trace"])})
    _write_json(out / "audit.json", rows)
    _write_json(out / "summary.json", summarize(rows, caps))
    _write_json(out / "factorial.json", factorial_audit(hold))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--child", choices=("calibration", "search", "holdout"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        worker(args.output, args.child)
    else:
        run(args.output)
