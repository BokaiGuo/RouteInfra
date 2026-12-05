"""Replay only the patch call from C-33, changing the failed example's rendering."""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

from scripts.evolve_feedback_trial import (
    MODEL,
    SERVER,
    SQLiteResearchStore,
    prepare,
    propose,
    write_json,
)
from scripts.evolve_probe_trial import MENU, PARENT, win


def digest(data):
    return hashlib.sha256(data).hexdigest()


def run(previous, out, *, action_status=False):
    out.mkdir(parents=True, exist_ok=False)
    old = json.loads((previous / "protocol.json").read_text())
    point = json.loads((previous / "results.json").read_text())["rows"]["C-33"]
    obs = json.loads((previous / "observations.json").read_text())["B"]
    plan, probe = point["plan"], point["probe"]
    obs.update(
        initial_action=plan["initial_action"],
        probe=MENU[plan["probe"]],
        predicted=plan["prediction"],
        measured_ratio=probe["alt_over_default"],
        observed=probe["direction"],
        conditional_plan=plan,
        selected_action=plan["if_match"],
    )
    parent = (PARENT / "kernel.c").read_bytes()
    failed, second = obs["prior_search_attempts"]
    assert (
        digest(parent) == old["parent_sha256"]
        and plan["prediction"] == probe["direction"]
    )
    assert (
        obs["selected_action"] == "blocking"
        and failed["measurement"]["failure"] == "correctness"
    )
    assert failed["source"].encode() == (previous / "C-33/kernel.c").read_bytes()
    arms = {
        "raw": failed,
        "outcome_first": {
            k: failed[k] for k in ("measurement", "input_cases", "source")
        },
        "receipt_only": {
            "measurement": failed["measurement"],
            "input_cases": failed["input_cases"],
            "source_sha256": digest(failed["source"].encode()),
        },
    }
    seeds = [1033, 1011, 1022]
    inputs = {
        "check": [(1, 4294967295), (23, 223)],
        "bench": [(371, 227), (420, 229)],
        "integration": [(141, 233), (211, 239)],
    }
    with urllib.request.urlopen(SERVER + "/api/tags", timeout=5) as r:
        model_hash = next(
            m["digest"] for m in json.load(r)["models"] if m["name"] == MODEL
        )
    protocol = {
        "model": MODEL,
        "digest": model_hash,
        "seeds": seeds,
        "observations": {
            k: {**obs, "prior_search_attempts": [v, second]} for k, v in arms.items()
        },
        "heldout": inputs,
        "pairs": 30,
        "one_patch_per_cell": True,
        "output_cap": 768,
        "duplicate": "byte equality with C-33 failed source",
        "blocking_rubric": "Source inspection: outer tile index plus inner traversal bounded to that tile in GEMM. "
        "Unrolling, loop interchange and naming a block size alone do not qualify.",
        "win": "eligible and lower 95% paired speedup bound >1.15; invalid proposals count as failures",
    }
    if action_status:
        original = protocol["observations"]
        protocol["observations"] = {
            f"{history}-{state}": (
                original[history] if state == "unchanged" else
                {**original[history], "initial_action_status": "superseded_by_selected_action"}
            )
            for history in ("raw", "receipt_only") for state in ("unchanged", "superseded")
        }
        protocol["question"] = "Does explicitly retiring the pre-probe action increase implemented blocking within a fixed history rendering?"
        protocol["primary"] = "paired difference in source-inspected blocking, all scheduled calls"
        inputs = protocol["heldout"] = {
            "check": [(1, 4294967295), (29, 241)], "bench": [(373, 251), (418, 257)],
            "integration": [(143, 263), (209, 269)],
        }
    write_json(out / "protocol.json", protocol)
    store = SQLiteResearchStore(out / "receipts.sqlite3")
    store.create_experiment(
        "feedback", manifest_digest=digest((out / "protocol.json").read_bytes())
    )
    rows = {}
    for i, seed in enumerate(seeds):
        order = list(protocol["observations"])
        if action_status and i % 2:
            order.reverse()
        for arm in order[i:] + order[:i]:
            label = f"{arm}-{seed}"
            path, usage, error = propose(
                out, label, parent.decode(), protocol["observations"][arm], seed
            )
            code = (path / "kernel.c").read_bytes() if not error else None
            rows[label] = {
                "usage": usage,
                "error": error,
                "source_sha256": digest(code) if code else None,
                "exact_copy": code == failed["source"].encode(),
            }
            print(label, rows[label]["exact_copy"], flush=True)
    write_json(out / "frozen.json", rows)
    test = prepare(out / "unseen-oracle", inputs, 30)
    baseline = test(PARENT, "parent", store)
    if not baseline["eligible"] or win(baseline):
        raise RuntimeError("invalid holdout baseline")
    cache = {digest(parent): baseline}
    for label, row in rows.items():
        key = row["source_sha256"]
        if key and key not in cache:
            cache[key] = test(out / label, label, store)
        card = row["error"] or cache[key]
        row.update(heldout=card, win=win(card))
    write_json(out / "results.json", {"parent": baseline, "rows": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--action-status", action="store_true")
    args = parser.parse_args()
    run(args.previous, args.out, action_status=args.action_status)
