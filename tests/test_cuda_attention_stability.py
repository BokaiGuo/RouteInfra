import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_cuda_attention_stability import C, F, MODES, ROUNDS, schedule, signal, summarize  # noqa: E402


def test_counterbalance_is_local_to_each_confirm_and_audit_block():
    rows = list(schedule(0, 307))
    assert len(rows) == 4 * ROUNDS
    for k, mode, role, orders in rows:
        assert mode in MODES
        assert orders.count((C, F)) == orders.count((F, C)) == 2
        group = [r[2] for r in rows if r[:2] == (k, mode)]
        assert group == (["confirm", "audit"] if k % 2 == 0 else ["audit", "confirm"])


def test_threshold_is_symmetric_and_near_equal_results_abstain():
    assert signal([{C: 100, F: 98}])["winner"] == "tie"
    assert signal([{C: 100, F: 96}])["winner"] == F
    assert signal([{C: 100, F: 104}])["winner"] == C


def test_flip_and_tie_are_distinct():
    blocks = []
    for k, mode, role, orders in schedule(0, 307):
        gap = 5 if role == "confirm" else (-5 if k % 2 == 0 else 0)
        pairs = [{"first": order[0], C: 20, F: 20 - gap} for order in orders]
        blocks.append({"mode": mode, "round": k, "role": role, "pairs": pairs, "signal": signal(pairs)})
    out = summarize([{"size": 307, "session": 0, "blocks": blocks, "profiles": {}}])
    assert out["eager"]["opposite_winners"] == ROUNDS // 2
    assert out["eager"]["transitions"][f"{F}->tie"] == ROUNDS // 2
