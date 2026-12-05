import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_cuda_switch_value_gate import (  # noqa: E402
    CALIBRATION_SIZES,
    HORIZONS,
    NEIGHBORS,
    TEST_SIZES,
    local_value,
)


def test_value_estimator_uses_distinct_nearest_shapes():
    horizon = HORIZONS[0]
    training = {
        (size, horizon): {"mean_net_value_s": size / 1000}
        for size in CALIBRATION_SIZES
    }

    estimate, neighbors = local_value(training, 2905, horizon)

    assert NEIGHBORS == 3
    assert neighbors == [2903, 2909, 2897]
    assert estimate == (2.903 + 2.909 + 2.897) / 3


def test_value_gate_test_shapes_are_disjoint_from_calibration():
    assert set(TEST_SIZES).isdisjoint(CALIBRATION_SIZES)
    assert len(TEST_SIZES) == len(set(TEST_SIZES))
