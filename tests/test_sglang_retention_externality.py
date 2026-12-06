from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_sglang_retention_externality import (
    BLOCKS, LENGTHS, MS, ORDERS, PHASES, PROCESSES, SCENARIOS, ProtectedPriority,
    assess, profile_audit, step_length,
)


def test_protected_priority_deprioritizes_target_descendants_for_eviction():
    root = SimpleNamespace(parent=None)
    node = lambda parent, token, time: SimpleNamespace(
        parent=parent, key=SimpleNamespace(token_ids=[token]), time=time)
    target = node(root, 42, 1)
    target_leaf = node(target, 17, 0)
    peer = node(root, 17, 10)
    lru = SimpleNamespace(get_priority=lambda n: n.time)
    assert ProtectedPriority(lru, 42).get_priority(peer) < ProtectedPriority(lru, 42).get_priority(target_leaf)
    assert ProtectedPriority(lru, -1).get_priority(peer) > ProtectedPriority(lru, -1).get_priority(target_leaf)


def row(length, scenario, arm):
    steps = {}
    for i, phase in enumerate(PHASES):
        n = step_length(length, scenario, phase)
        due = i * 165 * MS
        cost = 10 + 8 * (phase == "target" and arm == "host")
        steps[phase] = dict(length=n, token=i, output_digest="ok", cached_tokens=n - 16,
            due_ns=due, submitted_ns=due, first_ns=due + MS, completed_ns=due + cost * MS)
    return dict(arm=arm, steps=steps, update_ms=.5)


def test_profiler_requires_victim_displacement_and_ignores_small_input_copy():
    length, scenario = LENGTHS[0], "victim_returns"
    rows = {f"{length}/{scenario}/{i}": row(length, scenario, arm)
            for i, arm in enumerate(("host", "gpu"))}
    copies = {f"{key}/{phase}": {"bytes": 200 * 1024**2 if (i, phase) in (
        (0, "target"), (1, "peer"), (1, "target")) else 8192}
        for i, key in enumerate(rows) for phase in PHASES[2:]}
    coverage = dict.fromkeys(copies, 1)
    assert profile_audit(rows, copies, coverage)
    copies[f"{length}/{scenario}/1/peer"]["bytes"] = 0
    assert not profile_audit(rows, copies, coverage)


def test_externality_and_tail_gates_prevent_target_only_promotion():
    stages = [{f"{n}/{s}/{b}/{i}": row(n, s, arm)
               for n in LENGTHS for s in SCENARIOS for b in range(BLOCKS)
               for i, arm in enumerate(ORDERS[(p+b) % 2])} for p in range(PROCESSES)]
    witness = {f"{n}/{s}": 0 for n in LENGTHS for s in SCENARIOS}
    assert all(cell["passed"] for cell in assess(stages, witness).values())
    key = f"{LENGTHS[0]}/victim_returns"
    witness[key] = 200 * 1024**2
    assert not assess(stages, witness)[key]["passed"]
    witness[key] = 0
    steps = stages[0][f"{key}/0/1"]["steps"]
    steps["peer"]["first_ns"] += 6 * MS
    assert not assess(stages, witness)[key]["passed"]
