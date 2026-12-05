"""Paired feedback ablation on the calibrated uint32 GEMM fixture (local only)."""
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import urllib.request
from pathlib import Path

from scripts.calibrate_evolution_gemm import FIXTURE, FLAGS, MODEL
from routeinfra.research.performance_evolution import AssuranceLane, Candidate, Stage
from routeinfra.research.performance_evolution.harness import (
    BaselineProgram, CandidateProgram, LocalResearchHarness, artifact_digest,
)
from routeinfra.research.performance_evolution.store import SQLiteResearchStore

SERVER = "http://127.0.0.1:11434"
SEEDS = (11, 22, 33)
SEARCH = {"check": [(1, 3), (17, 7)], "bench": [(384, 43)], "integration": [(65, 97)]}
UNSEEN = {"check": [(3, 53), (31, 59)], "bench": [(351, 67), (400, 71)],
          "integration": [(127, 73), (193, 79)]}
TASK = ("Optimize this single-threaded uint32 row-major matrix product for unknown square sizes "
        "on a CPU, preserving its C interface, modular arithmetic and every output element. "
        "No IO, external libraries, special casing tests, or changes outside kernel.c. "
        "Return only JSON with key source containing the complete replacement C file.")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def prepare(root, inputs, pairs, *, trusted_baseline_source=None):
    root.mkdir()
    for filename in ("oracle.py", "driver.c"):
        shutil.copy(FIXTURE / filename, root)
    cc = "/usr/bin/gcc"
    subprocess.run([cc, *FLAGS, FIXTURE / "seed/kernel.c", root / "driver.c", "-o", root / "ref"],
                   check=True)
    cases = {}
    for group, rows in inputs.items():
        cases[group] = []
        for n, seed in rows:
            data = subprocess.check_output([root / "ref", str(n), str(seed)])
            if len(data) != 4*n*n:
                raise RuntimeError("invalid reference matrix")
            cases[group].append([n, seed, hashlib.sha256(data).hexdigest()])
    write_json(root / "cases.json", cases)
    mount = "/opt/routeinfra/input-0"
    baseline_exe = mount + "/ref"
    if trusted_baseline_source is not None:
        # Caller-supplied trusted fixture only. Never use model proposals here.
        (root / "baseline.c").write_text(trusted_baseline_source)
        subprocess.run([cc, *FLAGS, root / "baseline.c", root / "driver.c", "-o",
                        root / "baseline"], check=True)
        baseline_exe = mount + "/baseline"

    def command(binary, group):
        return ("/usr/bin/env", "ROUTEINFRA_PROFILE_BATCH_COUNT=4", "/usr/bin/python3",
                "-I", mount + "/oracle.py", binary, group)

    harness = LocalResearchHarness(
        programs={}, baseline=BaselineProgram(root, command(baseline_exe, "bench"),
                                              expected_digest=artifact_digest(root)),
        read_only_mounts=(root,), warmups=1, repetitions=pairs, profile_seed=20261202,
        lane=AssuranceLane.EMPIRICAL,
    )

    def evaluate(path, label, store):
        exe = "/workspace/mm"
        program = CandidateProgram(path, (cc, *FLAGS, "/candidate/kernel.c", mount + "/driver.c",
                                          "-o", exe), command(exe, "check"),
                                   profile_command=command(exe, "bench"),
                                   integration_command=command(exe, "integration"), timeout_seconds=20)
        candidate = Candidate(label, harness.register_program(program), (0,))
        ev = harness.evaluate(candidate)
        store.append_evaluation("feedback", candidate, ev)
        card = {"eligible": ev.evidence.eligible_for_archive,
                "receipt": ev.evidence.receipt_id, "artifact": candidate.artifact_digest}
        for stage in ev.stage_results:
            if stage.stage is Stage.HARDWARE and stage.speedup:
                card.update(speedup=stage.speedup, ci=[math.exp(x) for x in
                            json.loads(stage.metrics["bootstrap_95_log_speedup_ci"])])
                card["median_seconds"] = stage.metrics["candidate_median_seconds"]
            if stage.status.value not in ("pass", "not_applicable"):
                card.update(failure=stage.stage.value, detail=stage.detail[-500:])
        return card

    return evaluate


def propose(out, label, source, feedback, seed):
    root = out / label
    root.mkdir()
    body = {"model": MODEL, "stream": False, "format": "json",
            "options": {"seed": seed, "temperature": 0.4, "num_ctx": 4096, "num_predict": 768},
            "messages": [{"role": "system", "content": TASK}, {"role": "user", "content":
                          json.dumps({"current_source": source, "observation": feedback})}]}
    usage = {}
    try:
        request = urllib.request.Request(SERVER + "/api/chat", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=90) as response:
            reply = json.load(response)
        usage.update(prompt=reply["prompt_eval_count"], generated=reply["eval_count"])
        if reply.get("done_reason") != "stop" or usage["generated"] > 768:
            raise ValueError("incomplete or over-budget proposal")
        code = json.loads(reply["message"]["content"])["source"]
        if not isinstance(code, str) or not code.strip() or len(code.encode()) > 16000:
            raise ValueError("invalid replacement")
        (root / "kernel.c").write_text(code)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        return root, usage, {"eligible": False, "failure": "proposal", "detail": str(exc)[:200]}
    return root, usage, None


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    with urllib.request.urlopen(SERVER + "/api/tags", timeout=5) as r:
        digest = next(m["digest"] for m in json.load(r)["models"] if m["name"] == MODEL)
    protocol = {"model": MODEL, "model_digest": digest, "seeds": SEEDS, "search": SEARCH,
                "heldout": UNSEEN, "cpu_affinity": sorted(os.sched_getaffinity(0)),
                "train_pairs": 6, "holdout_pairs": 30, "fixed_workloads": 4,
                "per_arm_calls": 2, "shared_first_call": True, "num_predict_per_call": 768,
                "context_window": 4096, "temperature": 0.4, "flags": FLAGS, "task": TASK,
                "freeze": "best eligible of first and revision by search speedup; ties keep first",
                "success": "eligible and lower paired bootstrap 95% bound > 1.15 on unseen batch"}
    write_json(out / "protocol.json", protocol)
    store = SQLiteResearchStore(out / "receipts.sqlite3")
    store.create_experiment("feedback", manifest_digest=
                            hashlib.sha256((out / "protocol.json").read_bytes()).hexdigest())
    train = prepare(out / "search-oracle", SEARCH, 6)
    original = (FIXTURE / "seed/kernel.c").read_text()
    trials, frozen = {}, {}

    def attempt(label, source, observation, seed):
        root, usage, error = propose(out, label, source, observation, seed)
        card = error or train(root, label, store)
        trials[label] = {"usage": usage, "result": card}
        store.append_event("feedback", "attempt", {"label": label, **trials[label]})
        print(label, usage, card.get("speedup", card.get("failure")), flush=True)
        return card

    for i, seed in enumerate(SEEDS):
        first = f"s{seed}-first"
        card = attempt(first, original, "No previous evaluation.", seed)
        source_path = out / first / "kernel.c"
        source = source_path.read_text() if source_path.exists() else original
        for arm in (("direct", "feedback") if i % 2 == 0 else ("feedback", "direct")):
            label = f"s{seed}-{arm}"
            observation = ({k: v for k, v in card.items() if k not in ("artifact", "receipt")}
                           if arm == "feedback" else "Measurement withheld.")
            revised = attempt(label, source, observation, seed + 1000)
            pool = [(c["speedup"], name) for name, c in ((first, card), (label, revised))
                    if c["eligible"]]
            frozen[label] = max(pool, key=lambda x: x[0])[1] if pool else None
    write_json(out / "frozen.json", frozen)
    heldout = prepare(out / "heldout-oracle", UNSEEN, 30)
    by_digest = {}
    results = {}
    for arm, choice in frozen.items():
        if choice is None:
            results[arm] = {"success": False, "reason": "no eligible proposal"}
            continue
        key = trials[choice]["result"]["artifact"]
        if key not in by_digest:
            by_digest[key] = heldout(out / choice, "unseen-" + choice, store)
        card = by_digest[key]
        results[arm] = {"choice": choice, **card,
                        "success": card["eligible"] and card["ci"][0] > 1.15}
        print("heldout", arm, results[arm]["success"], card.get("speedup"), flush=True)
    write_json(out / "results.json", {"attempts": trials, "heldout": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
