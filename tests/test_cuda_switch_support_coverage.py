import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_cuda_switch_support_coverage import grade, paired_saving_us  # noqa: E402
from run_cuda_switch_support_coverage import COHORTS  # noqa: E402
from run_cuda_switch_support_shift import LEAD, RIVAL, loo_support_radius  # noqa: E402
from run_cuda_switch_value_gate import CALIBRATION_SIZES  # noqa: E402


def test_frozen_cohorts_cross_support_boundary():
    radius, _ = loo_support_radius(CALIBRATION_SIZES)
    sizes = [n for group in COHORTS.values() for n in group]
    assert len(sizes) == len(set(sizes)) == 26
    assert set(sizes).isdisjoint(CALIBRATION_SIZES)
    for cohort, group in COHORTS.items():
        for n in group:
            assert (min(abs(n - k) for k in CALIBRATION_SIZES) <= radius) == (
                cohort == "in_support"
            )


def test_direct_savings_use_within_pair_differences():
    samples = [
        {"pair": i, "config": config, "us": timing, "correct": True}
        for i, timings in enumerate(((8, 10), (21, 20), (34, 30)))
        for config, timing in zip((LEAD, RIVAL), timings)
    ]
    assert paired_saving_us(samples) == 1
    with pytest.raises(ValueError, match="incomplete"):
        paired_saving_us(samples[:-1])


def test_grade_charges_a_failed_purchase_and_distinguishes_missed_opportunities():
    missed = grade({"selected": LEAD, "bought": False}, 3, 1)
    wrong = grade({"selected": LEAD, "bought": True}, 3, 1)
    switched = grade({"selected": RIVAL, "bought": True}, 3, 1)
    assert missed["paying_not_bought"] and missed["net_s"] == 0
    assert wrong["paying_wrong_pick"] and wrong["net_s"] == -1
    assert switched["captured"] and switched["net_s"] == switched["oracle_net_s"] == 2
    assert grade({"selected": RIVAL, "bought": True}, 1, 1)["unpaying_purchase"]
