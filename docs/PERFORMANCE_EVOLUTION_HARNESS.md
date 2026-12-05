# Performance-Evolution Executable Harness

The `routeinfra.research.performance_evolution` package now has a local,
executable backend that can be passed directly to `PerformanceEvolution` as
its `CandidateEvaluator`. It binds a candidate's exact source tree to build,
correctness, symbolic verification, profiling, and integration results.

## Runtime requirements

- Linux with `bubblewrap` (`bwrap`) and `prlimit`.
- Python for the harness (`pip install -e '.[research]'` installs `z3-solver`).
- `mlir-opt` is required when a candidate declares MLIR files.
- Candidate and baseline commands run with network namespaces disabled,
  bounded CPU time, file size, open descriptors, and (by default) 32 GiB
  virtual address space.
- Z3 and MLIR checks use the same sandbox and resource-limited command runner;
  external verifier environments are mounted read-only. Missing sandbox or
  `prlimit` support stops the stage instead of running the verifier on the host.

The harness does not run candidate commands unsandboxed if `bwrap` or
`prlimit` is missing. Candidate source is mounted read-only at `/candidate`;
the private writable build/run directory is `/workspace`. Optional inputs can
be mounted read-only, and device nodes such as `/dev/nvidia0` can be explicitly
passed through with `device_mounts`.

## Minimal wiring

The orchestrator owns the stage commands. An agent registers a new source tree
after applying a patch; the harness computes its digest and returns the
identity used to construct the next `Candidate`.

```python
from pathlib import Path

from routeinfra.research.performance_evolution import (
    AssuranceLane,
    BaselineProgram,
    Candidate,
    CandidateProgram,
    LocalResearchHarness,
    MAPElitesArchive,
    PerformanceEvolution,
)

harness = LocalResearchHarness(
    programs={},
    baseline=BaselineProgram(
        artifact_root=Path("experiment/baseline"),
        profile_command=("./build/benchmark", "--input", "/opt/routeinfra/input-0/data.bin"),
    ),
    z3_python="/path/to/z3-venv/bin/python",
    mlir_opt="/path/to/llvm/bin/mlir-opt",
    mlir_library_dirs=("/path/to/llvm/lib",),
    read_only_mounts=(Path("experiment/data"),),
    warmups=2,
    repetitions=7,
    lane=AssuranceLane.EMPIRICAL,
)

candidate_program = CandidateProgram(
    artifact_root=Path("experiment/candidate"),
    build_command=("cmake", "-S", "/candidate", "-B", "/workspace/build"),
    correctness_command=("/workspace/build/check_correctness",),
    integration_command=("/workspace/build/run_integration_tests",),
    profile_command=("/workspace/build/benchmark", "--input", "/opt/routeinfra/input-0/data.bin"),
)
digest = harness.register_program(candidate_program)
candidate = Candidate("candidate-0001", digest, (0, 0))

# The same object performs the evaluator protocol used by ReAct search.
seed_evaluation = harness.evaluate(candidate)
search = PerformanceEvolution(
    archive=MAPElitesArchive(lane=AssuranceLane.EMPIRICAL),
    agent=agent,
    evaluator=harness,
)
result = search.run(seed=candidate, seed_evaluation=seed_evaluation, budget=8)
```

## Model-backed ReAct agent and CLI

`OpenAICompatibleReActAgent` performs a diagnosis call and a separate patch call
against an OpenAI-compatible `/chat/completions` endpoint. The candidate model
never controls build, correctness, integration, or profile commands. Its patch
is restricted to `allowed_paths`, may only modify existing files, and is
applied to a private copy; the resulting tree is content-hashed before the
harness accepts it.

After `pip install -e '.[research]'`, create a JSON manifest:

```json
{
  "assurance_lane": "empirical",
  "budget": 8,
  "seed": {
    "candidate_id": "seed",
    "artifact": "./candidate",
    "niche": [0, 0],
    "build_command": ["cmake", "-S", "/candidate", "-B", "/workspace/build"],
    "correctness_command": ["/workspace/build/check"],
    "integration_command": ["/workspace/build/integration"],
    "profile_command": ["/workspace/build/benchmark"],
    "timeout_seconds": 180
  },
  "baseline": {
    "artifact": "./baseline",
    "profile_command": ["/candidate/benchmark"]
  },
  "agent": {
    "endpoint": "http://127.0.0.1:8000/v1",
    "model": "your-coding-model",
    "allowed_paths": ["src/**/*.cpp", "src/**/*.h"]
  },
  "harness": {
    "warmups": 2,
    "repetitions": 7,
    "memory_limit_mb": 32768
  }
}
```

Run `OPENAI_API_KEY=... routeinfra-evolve experiment.json`. The endpoint can
also be a local OpenAI-compatible server; omit the API key when it does not
require authentication. The command evaluates the seed first, then runs the
requested number of diagnose→patch→build→correctness→profile→integration
iterations, writes receipts to `receipts.sqlite3`, preserves each proposed
candidate under `artifacts/<sha256>`, and prints candidate digests and stage receipts as JSON. Commands
and paths are interpreted in the sandbox: `/candidate` is the immutable source
tree and `/workspace` persists across stages of that candidate trial. The
baseline is a separate immutable artifact and must already contain its
benchmark executable; its `/candidate` mount refers to the baseline tree.
When Python dependencies are installed outside the system Python environment,
add their site-packages directory to `harness.python_path_mounts`; it is exposed
read-only and added to `PYTHONPATH`. Passing GPU device nodes through also
exposes host `/sys` read-only and NVIDIA driver metadata from
`/proc/driver/nvidia` when present, which CUDA initialization requires.

Treat both source and profiling data as potentially sensitive: they are sent
to the configured model endpoint. The agent API is provider-compatible, not a
claim that a particular model can produce valid HPC optimizations. A model
proposal is only a candidate; the harness remains the authority for execution
and admission.

Use `AssuranceLane.FORMAL` only when candidate artifacts include at least one
SMT-LIB obligation. Each obligation must encode the *negated property* (or
otherwise the trusted verification condition); Z3 must return `unsat`. A
candidate may also declare `.mlir` files, which are parsed with `mlir-opt`.
Z3 `sat` is a failure with a hashed model; `unknown`, timeout, malformed input,
missing tools, and execution failures are never promoted.

## Evidence boundary

- The artifact digest is a stable SHA-256 over relative file names, file
  contents, and permission bits. Symlinks and special files are rejected.
- Build, correctness, integration, and benchmark commands execute against a
  read-only source snapshot and a private writable workspace.
- Profiling compares paired baseline and candidate process wall time after
  warmups in balanced, seeded random order. The objective is the median
  log-ratio transformed back to speedup; receipts include the paired timings
  and a percentile bootstrap interval (not meaningful for smoke-size samples).
  Cooperative benchmark drivers can honor `ROUTEINFRA_PROFILE_BATCH_COUNT` to
  execute the same number of workloads on both sides. The duration target is
  advisory, not evidence that arbitrary commands honored it. See the
  [GEMM controls and experimental record](../examples/performance_evolution/gemm/notes.md).
  Timing includes sandbox/process startup; it is not a kernel-only
  measurement. Optional Nsight Compute collection accepts explicit metric names
  (`harness.ncu_metrics`) and stores raw CSV separately for baseline and
  candidate; counter failures never invalidate otherwise valid wall-time
  evidence and are recorded as unavailable with a failure class and digest.
  Counter collection is not enabled by default because it can require elevated
  device permissions and perturbs execution.
- The content-bound evaluation receipt includes stage statuses, digests,
  proof/counterexample/failure references, timing samples, and tool versions.
  CLI runs persist receipt/evidence/diagnostic cards in SQLite and preserve the
  exact seed, baseline, and proposed candidate trees. Receipt, run, and failure
  event rows are protected against ordinary SQL updates/deletes. Search/archive
  state is not yet restored on restart; interrupted proposal failures are stored
  as redacted error type/digest events.
- Hardware measurements record a profile-context digest over the candidate and
  baseline artifacts, command fingerprints, run limits, host CPU/platform facts,
  and GPU facts when `nvidia-smi` or `rocm-smi` is available. This identifies
  the observed environment but does not guarantee identical performance on
  another run.
- `mlir-opt` parsing and standalone SMT-LIB `unsat` do **not** prove that an
  arbitrary C/C++/Fortran candidate is equivalent to its baseline. The proof
  digest covers the supplied obligations and exact candidate artifact. A
  source-equivalence claim requires a trusted frontend that derives those
  obligations from both implementations and binds that derivation into the
  receipt.

The empirical lane remains separate from the formal lane. It skips symbolic
verification and records `not_applicable`; it still requires successful build,
correctness, profile, and integration stages before archive admission.
