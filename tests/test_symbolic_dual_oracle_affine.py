# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from scripts.run_symbolic_dual_oracle_affine import (
    COMPILER,
    _baseline_source,
    _compile,
    _driver_source,
    _kernel_source,
)


@pytest.mark.parametrize(("tile_i", "tile_j", "expected_equal"), [(1, 8, True), (2, 8, False)])
def test_rendered_tiling_matches_declared_dependence_behavior(
    tmp_path: Path, tile_i: int, tile_j: int, expected_equal: bool
) -> None:
    if not shutil.which(COMPILER):
        pytest.skip("GCC is unavailable")

    driver = tmp_path / "driver.c"
    baseline_source = tmp_path / "baseline.c"
    candidate_source = tmp_path / "candidate.c"
    baseline_binary = tmp_path / "baseline"
    candidate_binary = tmp_path / "candidate"
    driver.write_text(_driver_source())
    baseline_source.write_text(_baseline_source())
    candidate_source.write_text(_kernel_source(tile_i, tile_j))
    _compile(baseline_source, driver, baseline_binary)
    _compile(candidate_source, driver, candidate_binary)

    baseline = subprocess.check_output([baseline_binary, "17", "11"])
    candidate = subprocess.check_output([candidate_binary, "17", "11"])
    assert (candidate == baseline) is expected_equal
