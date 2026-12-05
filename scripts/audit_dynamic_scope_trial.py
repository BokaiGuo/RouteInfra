"""Recompute source-level tile attribution for an immutable dynamic-scope run."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from routeinfra.research.performance_evolution.harness import artifact_digest
from scripts.evolve_dynamic_scope_trial import _has_explicit_ij_tiling


def audit_run(root: Path) -> dict[str, Any]:
    root = root.resolve(strict=True)
    search = json.loads((root / "search_results.json").read_text(encoding="utf-8"))
    results_path = root / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    audit_rows: dict[str, Any] = {}
    for trial_id, trial in search.items():
        audit_rows[trial_id] = []
        for attempt in trial["attempts"]:
            label = f"{trial_id.split('-s')[0]}-s{trial['attempts'][0]['seed']}-t{attempt['step']}"
            source_path = root / label / "kernel.c"
            candidate = attempt.get("candidate")
            if not source_path.is_file():
                audit_rows[trial_id].append(
                    {
                        "step": attempt["step"],
                        "artifact_present": False,
                        "originally_attributed_tile": attempt["explicit_ij_tiling"],
                        "reanalysis_tile": False,
                    }
                )
                continue
            digest = artifact_digest(source_path.parent)
            if candidate and candidate.get("artifact") != digest:
                raise ValueError(f"artifact digest mismatch for {label}")
            source = source_path.read_text(encoding="utf-8")
            audit_rows[trial_id].append(
                {
                    "step": attempt["step"],
                    "scope_action": attempt["scope_action"],
                    "scope_status": attempt["scope_status"],
                    "artifact_digest": digest,
                    "originally_attributed_tile": attempt["explicit_ij_tiling"],
                    "reanalysis_tile": _has_explicit_ij_tiling(source),
                    "source_digest": "sha256:"
                    + hashlib.sha256(source.encode()).hexdigest(),
                    "search_speedup": candidate.get("speedup") if candidate else None,
                }
            )

    per_arm: dict[str, dict[str, int]] = {}
    for arm in results["arms"]:
        arm_rows = [row for key, row in audit_rows.items() if key.startswith(arm + "-")]
        per_arm[arm] = {
            "scheduled_proposals": sum(len(row) for row in arm_rows),
            "artifact_present": sum(
                bool(attempt.get("artifact_present", True))
                for row in arm_rows
                for attempt in row
            ),
            "actual_tile_proposals": sum(
                bool(attempt.get("reanalysis_tile"))
                for row in arm_rows
                for attempt in row
            ),
            "tile_proposals_admitted": sum(
                bool(attempt.get("reanalysis_tile"))
                and attempt.get("scope_status") == "admitted"
                for row in arm_rows
                for attempt in row
            ),
        }
    selected: dict[str, Any] = {}
    for key, outcome in results["per_seed"].items():
        choice = outcome["chosen"]
        label = choice["label"]
        if label == "parent":
            tile = False
            source_digest = None
        else:
            source_path = root / label / "kernel.c"
            expected = outcome["heldout"].get("artifact")
            if expected and artifact_digest(source_path.parent) != expected:
                raise ValueError(f"selected artifact changed after holdout: {label}")
            source = source_path.read_text(encoding="utf-8")
            tile = _has_explicit_ij_tiling(source)
            source_digest = "sha256:" + hashlib.sha256(source.encode()).hexdigest()
        selected[key] = {
            "label": label,
            "artifact_digest": outcome["heldout"].get("artifact"),
            "source_digest": source_digest,
            "reanalysis_tile": tile,
            "heldout_speedup": outcome["heldout"].get("speedup"),
            "heldout_ci_ratio": outcome["heldout"].get("ci"),
            "heldout_verified_fast": outcome["heldout_success"],
        }

    return {
        "analysis": "tile-attribution-reanalysis-v1",
        "source_results_sha256": "sha256:"
        + hashlib.sha256(results_path.read_bytes()).hexdigest(),
        "does_not_modify_original_receipts": True,
        "detector": (
            "recognizes constant or const-positive tile increments, optional "
            "k-blocking, bounded i/j point loops, and GEMM access expressions"
        ),
        "per_arm": per_arm,
        "selected_artifacts": selected,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit_run(args.run_dir)
    target = args.output or args.run_dir / "tile_attribution_reanalysis.json"
    target.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["per_arm"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
