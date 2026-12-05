#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Frozen, stratified holdout for the row-max probe purchase rule."""
import argparse
from pathlib import Path

from run_cuda_switch_support_shift import run

COHORTS = {
    "in_support": (2890, 2894, 2898, 2902, 2906, 2910, 2914, 2918, 2922, 2926),
    "near_outside": (2861, 2865, 2869, 2873, 2941, 2945, 2949, 2953),
    "far_historical_positive_neighborhood": (2103, 2107, 2115, 2119),
    "far_negative_control_region": (3361, 3461, 3561, 3661),
}
SEEDS = (31511, 31513, 31517, 31519, 31531)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--arch", default="sm_120")
    args = parser.parse_args()
    cohorts = {size: label for label, sizes in COHORTS.items() for size in sizes}
    run(args.output, args.arch, args.legacy, args.calibration,
        test_sizes=tuple(cohorts), cohorts=cohorts, seeds=SEEDS, order_seed=31510)
