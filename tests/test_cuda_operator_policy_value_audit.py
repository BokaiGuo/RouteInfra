from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_cuda_operator_policy_value import audit  # noqa: E402


def _receipt(value: float) -> dict[str, object]:
    return {
        "samples": [
            {"config": ["flash"], "us": value, "correct": True},
            {"config": ["cudnn"], "us": value - 1.0, "correct": True},
        ]
    }


def test_audit_decomposes_factor_main_effects_and_interaction(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "protocol.json").write_text(json.dumps({"reuse": 1000}))
    rows = []
    for size in (32, 64):
        for seed in (1, 2):
            rows.extend((
                {"size": size, "seed": seed, "mode": "eager", "held": _receipt(10)},
                {"size": size, "seed": seed, "mode": "graph", "held": _receipt(8)},
            ))
    (run / "holdout.json").write_text(json.dumps({
        "gpu_uuid": "gpu-1", "rows": rows,
    }))
    search_rows = []
    for size in (32, 64):
        for seed in (1, 2):
            search_rows.append({
                "size": size, "seed": seed, "mode": "graph",
                "capture_s": {"flash": 0.001, "cudnn": 0.002},
            })
    (run / "search.json").write_text(json.dumps({
        "gpu_uuid": "gpu-1", "rows": search_rows,
    }))

    result = audit(run)
    assert result["paired_contexts"] == 4
    assert result["factors"]["operator_variant_only"]["mean"] == 1.0
    assert result["factors"]["invocation_policy_only"]["mean"] == 2.0
    assert result["factors"]["combined_operator_and_invocation"]["mean"] == 3.0
    assert result["factors"]["operator_invocation_interaction"]["mean"] == 0.0
    assert result["analysis_status"] == "post_hoc_exploratory_reanalysis"


def test_audit_rejects_unpaired_cells(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "protocol.json").write_text(json.dumps({"reuse": 1}))
    row = {"size": 8, "seed": 1, "mode": "eager", "held": _receipt(10)}
    (run / "holdout.json").write_text(json.dumps({"gpu_uuid": "g", "rows": [row]}))
    (run / "search.json").write_text(json.dumps({"gpu_uuid": "g", "rows": []}))
    with pytest.raises(ValueError, match="paired"):
        audit(run)
