"""Prediction-before-measurement ablation; model code only runs in the existing harness."""
import argparse
import hashlib
import json
import os
import random
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

from scripts.evolve_feedback_trial import (
    FIXTURE, FLAGS, MODEL, SEARCH, SERVER, SQLiteResearchStore, prepare, propose, write_json,
)
from scripts.evolve_locality_trial import win
from routeinfra.research.performance_evolution.harness import artifact_digest

PARENT = FIXTURE / "accumulator"
SEEDS = (11, 22, 33)
TEST = {"check": [(7, 137), (39, 139)], "bench": [(359, 149), (408, 151)],
        "integration": [(131, 157), (201, 163)]}
MENU = {"vec": "disable GCC tree vectorization, same source, size 384 and input",
        "size": "size 383 instead of 384, same source and input generator, compare ns/n^3"}
ACTIONS = ["loop_order", "blocking", "simd", "unroll", "packing", "other"]
DIRECTIONS = ["slower", "similar", "faster"]


def make_probe(out):
    # Instrument the trusted fixture only. Never compile model output on the host.
    driver = (FIXTURE / "driver.c").read_text().replace(
        "    gemm(n, a, b, c);",
        """    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    gemm(n, a, b, c);
    clock_gettime(CLOCK_MONOTONIC, &end);
    fprintf(stderr, "%.0f\\n", 1e9*(end.tv_sec-start.tv_sec)+end.tv_nsec-start.tv_nsec);""")
    (out / "timer.c").write_text("#define _POSIX_C_SOURCE 200809L\n#include <time.h>\n" + driver)
    report = out / "vectorization.txt"
    for exe, extra in (("default", [f"-fopt-info-vec-all={report}"]),
                       ("novec", ["-fno-tree-vectorize"])):
        subprocess.run(["gcc", *FLAGS, *extra, PARENT / "kernel.c", out / "timer.c",
                        "-o", out / exe], check=True)
    return [line for line in report.read_text().splitlines() if "/kernel.c:" in line
            and ("optimized:" in line or "missed:" in line)][:12]


def probe(out, name, seed):
    start = time.monotonic()
    pairs = []
    orders = [0, 1]*4
    random.Random(seed).shuffle(orders)
    for order in orders:
        pair = {}
        for alt in (order, 1-order):
            n = 383 if alt and name == "size" else 384
            exe = "novec" if alt and name == "vec" else "default"
            proc = subprocess.run([out / exe, str(n), "43"], capture_output=True, check=True)
            expected = out / "search-oracle/ref"
            if proc.stdout != subprocess.check_output([expected, str(n), "43"]):
                raise RuntimeError("probe output mismatch")
            pair[alt] = int(proc.stderr) / n**3
        pairs.append([pair[0], pair[1]])
    ratio = statistics.median(b/a for a, b in pairs)
    return {"pairs_ns_per_n3": pairs, "order": orders, "alt_over_default": ratio,
            "direction": "slower" if ratio > 1.05 else "faster" if ratio < 0.95 else "similar",
            "wall_seconds": time.monotonic()-start}


def plan(source, observation, arm, seed, assigned, replay=False):
    task = {"source": source, "observation": observation, "initial_action_choices": ACTIONS,
            "instructions": "Return JSON with initial_action equal to exactly one listed action."}
    if arm in ("C", "R"):
        task.update(probes=MENU, assigned_probe=assigned, prediction_choices=DIRECTIONS,
                    instructions="Return JSON: initial_action (your intended edit before measurement), "
                    "probe (use assigned if non-null; otherwise choose one), prediction (alternative "
                    "normalized kernel time vs default; similar means within 5%). Use exact labels.")
        if replay:
            task["instructions"] += (" Also return hypothesis and rival (two different explanations),"
                                     " if_match and if_miss (different action labels from the list).")
    body = {"model": MODEL, "stream": False, "format": "json",
            "options": {"temperature": 0.4, "seed": seed, "num_ctx": 4096, "num_predict": 256 if replay else 128},
            "messages": [{"role": "user", "content": json.dumps(task)}]}
    with urllib.request.urlopen(urllib.request.Request(SERVER + "/api/chat",
            data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=90) as r:
        reply = json.load(r)
    data = json.loads(reply["message"]["content"])
    valid = (reply.get("done_reason") == "stop" and data.get("initial_action") in ACTIONS
             and (arm not in ("C", "R") or (data.get("probe") in MENU and
                  data.get("prediction") in DIRECTIONS and (not assigned or assigned == data["probe"]))))
    extra = {}
    if replay and arm in ("C", "R"):
        extra = {k: data.get(k) for k in ("hypothesis", "rival", "if_match", "if_miss")}
        valid = (valid and all(isinstance(extra[k], str) and extra[k].strip() for k in extra)
                 and extra["hypothesis"] != extra["rival"]
                 and extra["if_match"] in ACTIONS and extra["if_miss"] in ACTIONS
                 and extra["if_match"] != extra["if_miss"])
    return {**extra, "initial_action": data.get("initial_action"), "probe": data.get("probe"),
            "prediction": data.get("prediction"), "valid": valid,
            "tokens": [reply["prompt_eval_count"], reply["eval_count"]]}


def run(out, history_dir=None):
    out.mkdir(parents=True, exist_ok=False)
    source = (PARENT / "kernel.c").read_text()
    protocol = {"model": MODEL, "seeds": SEEDS, "parent_sha256": hashlib.sha256(source.encode()).hexdigest(),
                "affinity": sorted(os.sched_getaffinity(0)), "train": SEARCH, "heldout": TEST,
                "arms": ["A: timing", "B: diagnostic", "C: diagnostic+chosen", "R: diagnostic+random"],
                "menu": MENU, "random_assignments": random.Random(20261202).sample(["vec","size","vec"], 3),
                "plan_patch_token_caps": [128,768], "probe_pairs": 8, "search_pairs": 6,
                "unseen_pairs": 30, "direction_deadband": 0.05, "heldout_lower_bound": 1.15,
                "fallback": "eligible revision beats parent on search point estimate; otherwise parent"}
    history = []
    if history_dir:
        archived = json.loads((history_dir / "results.json").read_text())["rows"]
        for key in ("R-22", "C-33"):
            card = archived[key]["train"]
            tree = history_dir / key
            if artifact_digest(tree) != card["artifact"] or win(card):
                raise ValueError("ineligible history artifact")
            history.append({"source": (tree/"kernel.c").read_text(), "measurement": card,
                            "input_cases": SEARCH})
        protocol.update(history=history, arms=["A timing", "B + raw history", "C + chosen probe",
                                               "R + assigned probe"], plan_patch_token_caps=[256,768],
                        train={**SEARCH, "check": [(1, 4294967295), *SEARCH["check"]]},
                        heldout={"check": [(1, 4294967295), (19, 181)], "bench": [(379, 191), (412, 193)],
                                 "integration": [(139, 197), (207, 199)]},
                        archive="parent plus three independent revisions per arm; select on search only")
    write_json(out / "protocol.json", protocol)
    store = SQLiteResearchStore(out / "receipts.sqlite3")
    store.create_experiment("feedback", manifest_digest=hashlib.sha256((out / "protocol.json").read_bytes()).hexdigest())
    train = prepare(out / "search-oracle", protocol["train"], 6)
    parent = train(PARENT, "parent", store)
    if not parent["eligible"] or win(parent):
        raise RuntimeError("parent gate")
    report = make_probe(out)
    a = {k: parent[k] for k in ("eligible", "median_seconds", "speedup", "ci")}
    b = ({**a, "prior_search_attempts": history} if history_dir else
         {**a, "gcc_loop_report": report, "inner_k_stride_bytes_n384": {"a": 4, "b": 1536}})
    write_json(out / "observations.json", {"A": a, "B": b})
    rows = {}
    for i, seed in enumerate(SEEDS):
        arms = "ABCR"
        for arm in arms[i:]+arms[:i]:
            label = f"{arm}-{seed}"
            obs = dict(a if arm == "A" else b)
            row = rows[label] = {}
            try:
                commitment = plan(source, obs, arm, seed, protocol["random_assignments"][i] if arm=="R" else None,
                                  replay=bool(history_dir))
                store.append_event("feedback", "precommit", {"label": label, **commitment})
                row["plan"] = commitment
                if not commitment["valid"]:
                    raise ValueError("invalid commitment")
                obs["initial_action"] = commitment["initial_action"]
                if arm in ("C","R"):
                    name = commitment["probe"]
                    measurement = row["probe"] = probe(out, name, seed)
                    obs.update(probe=MENU[name], predicted=commitment["prediction"],
                               measured_ratio=measurement["alt_over_default"], observed=measurement["direction"])
                    if history_dir:
                        obs["conditional_plan"] = commitment
                        obs["selected_action"] = commitment["if_match" if measurement["direction"]
                                                           == commitment["prediction"] else "if_miss"]
                path, usage, error = propose(out, label, source, obs, seed+1000)
                row.update(patch_tokens=usage, train=error or train(path, label, store))
            except (KeyError, ValueError, OSError) as exc:
                row["train"] = {"eligible": False, "failure": str(exc)[:200]}
            card = row["train"]
            row["choose_revision"] = card["eligible"] and card["speedup"] > parent["speedup"]
            store.append_event("feedback", "frozen_trial", {"label": label, **row})
            print(label, card.get("speedup",card.get("failure")), flush=True)
    write_json(out / "frozen.json", rows)
    winners = {}
    for arm in "ABCR":
        candidates = [(parent["speedup"], "parent")] + [
            (row["train"]["speedup"], key) for key, row in rows.items()
            if key.startswith(arm+"-") and row["train"]["eligible"]]
        winners[arm] = max(candidates, key=lambda x: x[0])[1]
    write_json(out / "archive-selection.json", winners)
    test = prepare(out / "unseen-oracle", protocol["heldout"], 30)
    original = test(PARENT, "unseen-parent", store)
    if not original["eligible"] or win(original):
        raise RuntimeError("unseen parent gate")
    cache = {parent["artifact"]: original}
    for label, row in rows.items():
        card = row["train"]
        if card["eligible"]:
            key = card["artifact"]
            if key not in cache:
                cache[key] = test(out / label, "unseen-"+label, store)
            card = cache[key]
        row.update(heldout=card, revision_win=win(card), final_win=win(card if row["choose_revision"] else original))
    archive = {arm: {"choice": key, "heldout": original if key=="parent" else rows[key]["heldout"]}
               for arm, key in winners.items()}
    write_json(out / "results.json", {"parent": original, "rows": rows, "archive": archive})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--history-dir", type=Path, help="run frozen-history replay using prior active-probe receipts")
    args = parser.parse_args()
    run(args.out, args.history_dir)
