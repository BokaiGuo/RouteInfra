import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_cuda_switch_support_shift import (  # noqa: E402
    TEST_SIZES,
    loo_support_radius,
)
from run_cuda_switch_value_gate import CALIBRATION_SIZES  # noqa: E402


def test_support_radius_is_derived_from_leave_one_shape_out_gaps():
    radius, distances = loo_support_radius(CALIBRATION_SIZES)

    assert distances == {
        2887: 6,
        2893: 4,
        2897: 4,
        2903: 6,
        2909: 6,
        2917: 8,
        2927: 10,
    }
    assert radius == 10


def test_holdout_is_a_nonadjacent_block_outside_frozen_support():
    radius, _ = loo_support_radius(CALIBRATION_SIZES)

    assert len(TEST_SIZES) == len(set(TEST_SIZES))
    assert max(CALIBRATION_SIZES) < min(TEST_SIZES)
    assert all(
        min(abs(size - known) for known in CALIBRATION_SIZES) > radius
        for size in TEST_SIZES
    )
