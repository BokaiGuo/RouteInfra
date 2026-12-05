from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_cuda_action_trace_boundary as experiment


def test_trace_siblings_have_same_marginals_and_arrival_count():
    for family in range(len(experiment.FAMILIES)):
        clustered = experiment.sequence(family, "clustered")
        spread = experiment.sequence(family, "spread")
        assert len(clustered) == len(spread)
        assert Counter(clustered) == Counter(spread)
        assert clustered != spread


def test_fixed_protocol_keeps_calibration_out_of_heldout_families():
    assert set(experiment.SEEDS) == {9017, 9041, 9067}
    assert len(experiment.FAMILIES) == 4
    assert experiment.MIN_RELATIVE_MARGIN == 0.02
