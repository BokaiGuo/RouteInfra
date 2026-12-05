# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys

import pytest

from routeinfra.research.performance_evolution import (
    BaselineProgram,
    Candidate,
    CandidateProgram,
    Diagnosis,
    LocalResearchHarness,
    OpenAICompatibleReActAgent,
    SQLiteResearchStore,
)
from routeinfra.research.performance_evolution.harness import artifact_digest
from routeinfra.research.performance_evolution.cli import run_manifest


class _Responses:
    def __init__(self, contents: list[str]) -> None:
        self.contents = contents
        self.prompts: list[str] = []

    def handler(self):
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                owner.prompts.append(payload["messages"][-1]["content"])
                content = owner.contents.pop(0)
                body = json.dumps(
                    {"choices": [{"message": {"content": content}}]}
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                pass

        return Handler


def _agent(tmp_path, responses, allowed_paths=("kernel.py",)):
    server = ThreadingHTTPServer(("127.0.0.1", 0), responses.handler())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    baseline_root = tmp_path / "baseline"
    baseline_root.mkdir()
    (baseline_root / "run.py").write_text("pass\n")
    harness = LocalResearchHarness(
        programs={},
        baseline=BaselineProgram(
            artifact_root=baseline_root,
            profile_command=(sys.executable, "/candidate/run.py"),
        ),
    )
    agent = OpenAICompatibleReActAgent(
        harness=harness,
        endpoint=f"http://127.0.0.1:{server.server_port}/v1",
        model="test-model",
        allowed_paths=allowed_paths,
    )
    return agent, server, thread, harness


def _seed(harness, root: Path) -> Candidate:
    root.mkdir()
    (root / "kernel.py").write_text("VALUE = 1\n")
    (root / "run.py").write_text("print('ok')\n")
    digest = harness.register_program(
        CandidateProgram(
            artifact_root=root,
            build_command=(sys.executable, "-c", "pass"),
            correctness_command=(sys.executable, "/candidate/run.py"),
        )
    )
    return Candidate("seed", digest, (1, 0))


def test_openai_compatible_react_agent_creates_digest_bound_child(tmp_path):
    patch = (
        "--- a/kernel.py\n"
        "+++ b/kernel.py\n"
        "@@ -1 +1 @@\n"
        "-VALUE = 1\n"
        "+VALUE = 2\n"
    )
    responses = _Responses(
        [
            json.dumps(
                {
                    "bottleneck": "scalar loop",
                    "hypothesis": "vectorized update reduces Python overhead",
                    "evidence_refs": ["profile:kernel.py"],
                }
            ),
            json.dumps({"patch": patch}),
        ]
    )
    agent, server, thread, harness = _agent(tmp_path, responses)
    try:
        parent = _seed(harness, tmp_path / "seed")
        diagnosis = agent.diagnose(parent, {"runtime_ms": 12}, ("prior failed attempt",))
        child = agent.propose(parent, diagnosis)

        child_program = harness.programs[child.artifact_digest]
        assert child.parent_id == "seed"
        assert child.hypothesis == diagnosis.hypothesis
        assert artifact_digest(child_program.artifact_root) == child.artifact_digest
        assert (child_program.artifact_root / "kernel.py").read_text() == "VALUE = 2\n"
        assert (tmp_path / "seed" / "kernel.py").read_text() == "VALUE = 1\n"
        assert len(responses.prompts) == 2
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_repeated_identical_patch_has_unique_trial_identity(tmp_path):
    patch = "--- a/kernel.py\n+++ b/kernel.py\n@@ -1 +1 @@\n-VALUE = 1\n+VALUE = 2\n"
    responses = _Responses(
        [
            json.dumps({"bottleneck": "x", "hypothesis": "y"}),
            json.dumps({"patch": patch}),
            json.dumps({"patch": patch}),
        ]
    )
    agent, server, thread, harness = _agent(tmp_path, responses)
    try:
        parent = _seed(harness, tmp_path / "seed")
        diagnosis = agent.diagnose(parent, {}, ())

        first = agent.propose(parent, diagnosis)
        second = agent.propose(parent, diagnosis)

        assert first.candidate_id != second.candidate_id
        assert first.artifact_digest == second.artifact_digest
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_manifest_runs_agent_through_real_harness_and_profiler(tmp_path):
    if not shutil.which("bwrap") or not shutil.which("prlimit"):
        pytest.skip("bubblewrap and prlimit are required for executable harness test")
    patch = (
        "--- a/kernel.py\n+++ b/kernel.py\n@@ -1 +1 @@\n"
        "-VALUE = 1\n+VALUE = 2\n"
    )
    responses = _Responses(
        [
            json.dumps({"bottleneck": "launch", "hypothesis": "change constant"}),
            json.dumps({"patch": patch}),
        ]
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), responses.handler())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        candidate = tmp_path / "candidate"
        candidate.mkdir()
        (candidate / "kernel.py").write_text("VALUE = 1\n")
        (candidate / "run.py").write_text("print('candidate')\n")
        baseline = tmp_path / "baseline"
        baseline.mkdir()
        (baseline / "run.py").write_text("print('baseline')\n")
        manifest = {
            "assurance_lane": "empirical",
            "budget": 1,
            "experiment_dir": "experiment-output",
            "seed": {
                "artifact": "candidate",
                "build_command": [sys.executable, "-c", "pass"],
                "correctness_command": [sys.executable, "/candidate/run.py"],
                "integration_command": [sys.executable, "/candidate/run.py"],
                "profile_command": [sys.executable, "/candidate/run.py"],
            },
            "baseline": {
                "artifact": "baseline",
                "profile_command": [sys.executable, "/candidate/run.py"],
            },
            "agent": {
                "endpoint": f"http://127.0.0.1:{server.server_port}/v1",
                "model": "local-test",
                "allowed_paths": ["kernel.py"],
            },
            "harness": {"warmups": 0, "repetitions": 1},
        }
        manifest_path = tmp_path / "experiment.json"
        manifest_path.write_text(json.dumps(manifest))

        result = run_manifest(manifest_path)

        assert result["trials"][0]["evaluation"]["eligible_for_archive"]
        assert result["trials"][0]["evaluation"]["stages"][3]["status"] == "pass"
        persisted = SQLiteResearchStore(result["receipt_database"]).list_evaluations(
            result["experiment_id"]
        )
        assert len(persisted) == 2
        child_artifact = (
            Path(result["experiment_dir"])
            / "artifacts"
            / result["trials"][0]["artifact_digest"].removeprefix("sha256:")
        )
        assert artifact_digest(child_artifact) == result["trials"][0]["artifact_digest"]
        baseline_artifact = (
            Path(result["experiment_dir"])
            / "artifacts"
            / result["baseline_artifact_digest"].removeprefix("sha256:")
        )
        assert artifact_digest(baseline_artifact) == result["baseline_artifact_digest"]
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_manifest_rejects_receipt_store_inside_source_artifacts(tmp_path):
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    manifest = {
        "experiment_dir": "candidate",
        "seed": {
            "artifact": "candidate",
            "build_command": ["cmake"],
            "correctness_command": ["check"],
        },
        "baseline": {"artifact": "baseline", "profile_command": ["bench"]},
        "agent": {},
    }
    manifest_path = tmp_path / "experiment.json"
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="separate"):
        run_manifest(manifest_path)

    assert list(candidate.iterdir()) == []


@pytest.mark.parametrize(
    "patch",
    [
        "--- a/other.py\n+++ b/other.py\n@@ -1 +1 @@\n-a\n+b\n",
        "--- a/../escape.py\n+++ b/../escape.py\n@@ -1 +1 @@\n-a\n+b\n",
        "--- a/kernel.py\n+++ b/kernel.py\n@@ -1 +1 @@\n-VALUE = 1\n+VALUE = 2\n"
        "--- a/run.py\n+++ b/run.py\n@@ -1 +1 @@\n-print('ok')\n+raise SystemExit(9)\n",
    ],
)
def test_react_agent_rejects_unsafe_or_unlisted_patch_paths(tmp_path, patch):
    responses = _Responses(
        [
            json.dumps({"bottleneck": "x", "hypothesis": "y"}),
            json.dumps({"patch": patch}),
        ]
    )
    agent, server, thread, harness = _agent(tmp_path, responses)
    try:
        parent = _seed(harness, tmp_path / "seed")
        diagnosis = Diagnosis("x", "y")
        with pytest.raises(ValueError):
            agent.propose(parent, diagnosis)
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
