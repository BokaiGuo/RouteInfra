# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from scripts.run_dual_oracle_scaling import (
    FLAGS,
    _driver_source,
    _feedback,
    _mlir_source,
    _source_code,
)


def test_schedule_renderer_preserves_outputs_for_tail_dimensions(tmp_path: Path):
    compiler = shutil.which("gcc")
    if compiler is None:
        import pytest

        pytest.skip("gcc is unavailable")
    driver = tmp_path / "driver.c"
    driver.write_text(_driver_source(), encoding="utf-8")
    baseline_source = tmp_path / "baseline.c"
    baseline_source.write_text(
        _source_code("pointwise", 1, 1, ("i", "j")), encoding="utf-8"
    )
    baseline = tmp_path / "baseline"
    subprocess.run(
        [compiler, *FLAGS, str(baseline_source), str(driver), "-o", str(baseline)],
        check=True,
        capture_output=True,
        text=True,
    )
    dimensions = (2, 3, 7, 17, 31, 32, 33, 257)
    for tile_i, tile_j in ((1, 1), (1, 8), (2, 4), (4, 8)):
        for order in (("i", "j"), ("j", "i")):
            source = tmp_path / f"candidate-{tile_i}-{tile_j}-{order[0]}.c"
            source.write_text(
                _source_code("pointwise", tile_i, tile_j, order),
                encoding="utf-8",
            )
            binary = source.with_suffix("")
            subprocess.run(
                [compiler, *FLAGS, str(source), str(driver), "-o", str(binary)],
                check=True,
                capture_output=True,
                text=True,
            )
            for n in dimensions:
                expected = subprocess.check_output([str(baseline), str(n), "271"])
                actual = subprocess.check_output([str(binary), str(n), "271"])
                assert actual == expected, (tile_i, tile_j, order, n)


def test_feedback_arms_redact_nonassigned_oracle_fields():
    outcome = {
        "public_tests_passed": True,
        "symbolic_status": "fail",
        "symbolic_counterexample": "witness",
        "speedup": 0.8,
        "measurement_valid": True,
        "diagnostic_card": {
            "hardware_feedback": {"measured_speedup": 0.8},
            "static_layout": {"innermost_axis": "j"},
            "profile_metrics": {"median": 1.25},
        },
    }
    assert _feedback("public_only", outcome) == {
        "public_tests_passed": True,
        "previous_action": None,
    }
    assert "speedup" not in _feedback("public_symbolic", outcome)
    dual_feedback = _feedback("dual_oracle", outcome)
    assert dual_feedback["hardware"]["diagnostic"]["measured_speedup"] == 0.8
    assert "profile_metrics" not in dual_feedback["hardware"]


def test_mlir_renderer_keeps_declared_iteration_order():
    source = _mlir_source("pointwise", 2, 4, ("j", "i"))
    assert source.index("affine.for %j") < source.index("affine.for %i")


def test_dependence_kernel_has_legal_baseline_and_illegal_reordering(tmp_path: Path):
    compiler = shutil.which("gcc")
    if compiler is None:
        import pytest

        pytest.skip("gcc is unavailable")
    driver = tmp_path / "driver.c"
    driver.write_text(_driver_source(), encoding="utf-8")
    binaries = {}
    for label, tile, order in (
        ("baseline", (1, 1), ("i", "j")),
        ("reordered", (1, 1), ("j", "i")),
        ("tiled", (2, 1), ("i", "j")),
    ):
        source = tmp_path / f"{label}.c"
        source.write_text(
            _source_code("dependence", *tile, order),
            encoding="utf-8",
        )
        binary = tmp_path / label
        subprocess.run(
            [compiler, *FLAGS, str(source), str(driver), "-o", str(binary)],
            check=True,
            capture_output=True,
            text=True,
        )
        binaries[label] = binary
    for n in (17, 31, 63):
        baseline = subprocess.check_output([str(binaries["baseline"]), str(n), "271"])
        assert (
            subprocess.check_output([str(binaries["tiled"]), str(n), "271"])
            != baseline
        )
        assert (
            subprocess.check_output([str(binaries["reordered"]), str(n), "271"])
            != baseline
        )
