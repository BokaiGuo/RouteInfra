"""Compare total time vs total time + measured access-order contrast."""
import argparse
import hashlib
import json
import os
import urllib.request
from pathlib import Path

from scripts.evolve_feedback_trial import (
    FIXTURE, FLAGS, MODEL, SEARCH, SERVER, TASK, SQLiteResearchStore,
    prepare, propose, write_json,
)

SEEDS = (11, 22, 33, 44, 55, 66)
UNSEEN = {"check": [(5, 83), (37, 89)], "bench": [(353, 101), (416, 103)],
          "integration": [(123, 107), (197, 109)]}


def win(card):
    return card["eligible"] and card["ci"][0] > 1.15


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    parent = FIXTURE / "seed"
    source = (parent / "kernel.c").read_text()
    with urllib.request.urlopen(SERVER + "/api/tags", timeout=5) as r:
        digest = next(m["digest"] for m in json.load(r)["models"] if m["name"] == MODEL)
    protocol = {"model": MODEL, "digest": digest, "task": TASK, "parent_sha256":
                hashlib.sha256(source.encode()).hexdigest(), "seeds": SEEDS, "search": SEARCH,
                "holdout": UNSEEN, "flags": FLAGS, "cpu": sorted(os.sched_getaffinity(0)),
                "pairs": {"feedback_measurements": 30, "selection": 6, "heldout": 30},
                "budget": "one revision per arm and seed, 768 output tokens, 4096 context, temp 0.4",
                "primary": "all scheduled revisions; eligible and heldout lower 95% bound >1.15, parent nonwinner",
                "fallback": "choose revision only if eligible and search point estimate exceeds parent's",
                "contrast": "timing at identical n=384 with innermost B traversal contiguous vs strided, no code"}
    write_json(out / "protocol.json", protocol)
    store = SQLiteResearchStore(out / "receipts.sqlite3")
    store.create_experiment("feedback", manifest_digest=hashlib.sha256(
        (out / "protocol.json").read_bytes()).hexdigest())
    probe = prepare(out / "probe-oracle", SEARCH, 30)
    control = out / "probe"
    control.mkdir()
    a, b = ("for (unsigned j = 0; j < n; ++j)", "for (unsigned k = 0; k < n; ++k)")
    assert source.count(a) == source.count(b) == 1
    (control / "kernel.c").write_text(source.replace(a, "@").replace(b, a).replace("@", b))
    p, c = probe(parent, "parent", store), probe(control, "probe", store)
    if not p["eligible"] or not c["eligible"] or win(p):
        raise RuntimeError("feedback calibration failed; see receipts")
    base = {"n": 384, "four_products_end_to_end_ms": round(1000*p["median_seconds"], 2)}
    contrast = {**base, "same_workload_control": {
        "only_change": "traversal of right matrix in inner loop is contiguous instead of strided",
        "four_products_end_to_end_ms": round(1000*c["median_seconds"], 2)}}
    write_json(out / "observations.json", {"total": base, "contrast": contrast})
    train = prepare(out / "search-oracle", SEARCH, 6)
    train_parent = train(parent, "selection-parent", store)
    if not train_parent["eligible"]:
        raise RuntimeError("selection baseline failed")
    attempts, choices = {}, {}
    for i, seed in enumerate(SEEDS):
        arms = [("total", base), ("contrast", contrast)]
        for arm, obs in (arms if i % 2 == 0 else reversed(arms)):
            label = f"{arm}-{seed}"
            path, usage, error = propose(out, label, source, obs, seed)
            card = error or train(path, label, store)
            attempts[label] = {"usage": usage, "card": card}
            store.append_event("feedback", "attempt", {"id": label, **attempts[label]})
            choices[label] = label if card["eligible"] and card["speedup"] > train_parent["speedup"] else "parent"
            print(label, card.get("speedup", card.get("failure")), flush=True)
    write_json(out / "frozen.json", choices)
    test = prepare(out / "heldout-oracle", UNSEEN, 30)
    parent_test = test(parent, "test-parent", store)
    if not parent_test["eligible"] or win(parent_test):
        raise RuntimeError("holdout parent not a valid nonwinner")
    cache = {p["artifact"]: parent_test}
    rows = {}
    for label, item in attempts.items():
        card = item["card"]
        if card["eligible"]:
            if card["artifact"] not in cache:
                cache[card["artifact"]] = test(out / label, "test-" + label, store)
            card = cache[card["artifact"]]
        final = card if choices[label] == label else parent_test
        rows[label] = {"revision": card, "revision_win": win(card), "choice": choices[label],
                       "final_speedup": final.get("speedup"), "final_win": win(final)}
    write_json(out / "results.json", {"parent": parent_test, "attempts": attempts, "results": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
