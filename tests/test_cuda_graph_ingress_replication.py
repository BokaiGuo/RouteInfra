from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_cuda_graph_ingress_replication as trial


def test_frozen_pair_changes_order_not_shape_counts():
    assert len({n for pair in trial.FAMILIES for n in pair}) == 2 * len(trial.FAMILIES)
    for family in range(len(trial.FAMILIES)):
        workloads = trial.recapture.workloads(family, families=trial.FAMILIES)
        assert Counter(workloads["short"][0]) == Counter(workloads["long"][0])


def test_sham_requires_both_patterns_and_rejects_both_directions():
    blocks = [{"pattern": p, "gates_pass": True, "net_s": 0} for p in trial.PATTERNS]
    assert trial.sham_pass({"blocks": blocks})
    assert not trial.sham_pass({"blocks": [blocks[0]] * 2})
    for delta in (-.016, .016):
        assert not trial.sham_pass({"blocks": [blocks[0], {**blocks[1], "net_s": delta}]})
    assert not trial.sham_pass({"blocks": [blocks[0], {**blocks[1], "gates_pass": False}]})


def test_calibration_selects_only_on_independent_family_support_and_all_hard_gates():
    families = {}
    for family in range(4):
        families[str(family)] = {
            "1": {"short_net_s": [-.025, -.022], "long_net_s": [.03, .04],
                  "short_gates_pass": True, "long_gates_pass": True}
        }
    families["3"]["1"]["short_gates_pass"] = False
    calibration = {"families": {"families": families}}
    eligible, support, selected = trial.select_calibrated_limit(calibration)
    assert eligible == [1]
    assert support[1] == [0, 1, 2]
    assert selected == 1

    families["2"]["1"]["long_gates_pass"] = False
    eligible, _, selected = trial.select_calibrated_limit(calibration)
    assert eligible == []
    assert selected is None


def test_supplement_families_are_new_relative_to_calibration_and_primary_holdout():
    all_families = (trial.FAMILIES + trial.CALIBRATION_FAMILIES
                    + trial.SUPPLEMENT_FAMILIES)
    flattened = [shape for pair in all_families for shape in pair]
    assert len(flattened) == len(set(flattened))
