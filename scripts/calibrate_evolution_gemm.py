"""Single-node measurement calibration, optionally followed by a local ReAct trial."""
import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

from routeinfra.research.performance_evolution import (
    AssuranceLane, Candidate, MAPElitesArchive, PerformanceEvolution, Stage, StageStatus,
)
from routeinfra.research.performance_evolution.agent import OpenAICompatibleReActAgent
from routeinfra.research.performance_evolution.harness import (
    BaselineProgram, CandidateProgram, LocalResearchHarness, artifact_digest,
)
from routeinfra.research.performance_evolution.store import SQLiteResearchStore


FIXTURE = Path(__file__).resolve().parents[1] / "examples/performance_evolution/gemm"
FLAGS = ["-std=c11", "-O3", "-march=native"]
MODEL = "qwen2.5-coder:7b"


def run(out, model_trial):
    out.mkdir(parents=True, exist_ok=False)
    trusted = out / "oracle"
    trusted.mkdir()
    for file in ("driver.c", "oracle.py"):
        shutil.copy(FIXTURE / file, trusted)
    src = FIXTURE / "seed/kernel.c"
    cc = "/usr/bin/gcc"
    # Only the shipped reference is compiled on the host; proposals never are.
    subprocess.run([cc, *FLAGS, src, trusted / "driver.c", "-o", trusted / "ref"], check=True)
    cases = {}
    for group, inputs in {"check": [(1, 3), (17, 7), (32, 13)],
                          "bench": [(384, 43)], "integration": [(65, 97), (129, 31)]}.items():
        cases[group] = []
        for n, seed in inputs:
            raw = subprocess.check_output([trusted / "ref", str(n), str(seed)])
            assert len(raw) == n*n*4
            cases[group].append((n, seed, hashlib.sha256(raw).hexdigest()))
    (trusted / "cases.json").write_text(json.dumps(cases))
    store = SQLiteResearchStore(out / "receipts.sqlite3")
    mount = "/opt/routeinfra/input-0"

    def check(exe, group):
        return ("/usr/bin/python3", "-I", mount + "/oracle.py", exe, group)

    protocol = {"cases": cases, "oracle_digest": artifact_digest(trusted),
                "flags": FLAGS, "compiler": subprocess.check_output([cc, "--version"], text=True).splitlines()[0],
                "warmups": 2, "pairs": 30, "null_ci_contains_zero": True,
                "positive_log_ci_lower_gt": math.log(1.15),
                "model": MODEL if model_trial else None}
    store.create_experiment("gemm", manifest_digest=hashlib.sha256(json.dumps(protocol).encode()).hexdigest())
    store.append_event("gemm", "protocol", protocol)
    h = LocalResearchHarness(programs={}, baseline=BaselineProgram(trusted, check(mount + "/ref", "bench")),
                             read_only_mounts=(trusted,), warmups=2, repetitions=30,
                             profile_seed=20261202, profile_min_duration_seconds=0.125,
                             profile_budget_seconds=180, lane=AssuranceLane.EMPIRICAL)
    text = src.read_text()
    j, k = ("for (unsigned j = 0; j < n; ++j)", "for (unsigned k = 0; k < n; ++k)")
    variants = {"null": text, "positive": text.replace(j, "@").replace(k, j).replace("@", k),
                "negative": text.replace("k < n", "k + 1 < n")}
    results = {}
    for name, content in variants.items():
        root = out / name
        root.mkdir()
        (root / "kernel.c").write_text(content)
        binary = "/workspace/mm"
        program = CandidateProgram(root, (cc, *FLAGS, "/candidate/kernel.c", mount + "/driver.c", "-o", binary),
                                   check(binary, "check"), integration_command=check(binary, "integration"),
                                   profile_command=check(binary, "bench"))
        cand = Candidate(name, h.register_program(program), (0,))
        ev = h.evaluate(cand)
        store.append_evaluation("gemm", cand, ev)
        if name == "null":
            seed_candidate, seed_eval = cand, ev
        results[name] = {"speedup": ev.evidence.speedup if ev.evidence.measurement_valid else None,
                         "eligible": ev.evidence.eligible_for_archive,
                         "stages": {r.stage.value: r.status.value for r in ev.stage_results}}
    def ci(name):
        row = next(r for r in store.list_evaluations("gemm") if r["candidate_id"] == name)
        stage = next(s for s in row["stages"] if s["stage"] == Stage.HARDWARE.value)
        raw = stage["metrics"].get("bootstrap_95_log_speedup_ci")
        return json.loads(raw) if raw else None

    results["null"]["ci95_log_speedup"] = ci("null")
    results["positive"]["ci95_log_speedup"] = ci("positive")
    calibrated = (results["null"]["eligible"] and results["null"]["ci95_log_speedup"] is not None
                  and results["null"]["ci95_log_speedup"][0] <= 0 <= results["null"]["ci95_log_speedup"][1]
                  and results["positive"]["eligible"] and results["positive"]["ci95_log_speedup"] is not None
                  and results["positive"]["ci95_log_speedup"][0] > math.log(1.15)
                  and results["negative"]["stages"].get(Stage.CORRECTNESS.value) == StageStatus.FAIL.value
                  and Stage.HARDWARE.value not in results["negative"]["stages"])
    if calibrated and model_trial:
        agent = OpenAICompatibleReActAgent(harness=h, endpoint="http://localhost:11434/v1", model=MODEL,
                                           allowed_paths=("kernel.c",), api_key_env="ROUTEINFRA_LOCAL_ONLY_KEY",
                                           temperature=0, artifact_store=out / "proposals")
        search = PerformanceEvolution(archive=MAPElitesArchive(lane=h.lane), agent=agent, evaluator=h)
        try:
            trial, = search.run(seed=seed_candidate, seed_evaluation=seed_eval, budget=1).trials
        except (ValueError, RuntimeError) as exc:
            results["react"] = {"error": str(exc)[:500]}
        else:
            store.append_evaluation("gemm", trial.candidate, trial.evaluation, retained=trial.retained,
                                    diagnosis=vars(trial.diagnosis))
            e = trial.evaluation.evidence
            results["react"] = {"eligible": e.eligible_for_archive,
                                "speedup": e.speedup if e.measurement_valid else None}
    report = {"calibrated": calibrated, "arms": results}
    store.append_event("gemm", "outcome", report)
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return calibrated


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="fresh output directory")
    parser.add_argument("--model-trial", action="store_true")
    args = parser.parse_args()
    sys.exit(not run(args.out, args.model_trial))
