# SPDX-License-Identifier: Apache-2.0
"""Complete the blinded holdout phase for an already-finished scope search.

This command does not generate proposals or change search-time choices. It
reconstructs the preregistered holdout evaluator, verifies every selected
artifact digest, evaluates each unique selected artifact once, and writes the
same ``results.json`` contract consumed by ``audit_dynamic_scope_trial.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from routeinfra.research.performance_evolution.harness import artifact_digest
from routeinfra.research.performance_evolution.store import SQLiteResearchStore
from scripts.evolve_dynamic_scope_trial import (
    PARENT,
    _card,
    _has_explicit_ij_tiling,
    _positive,
    write_json,
)
from scripts.evolve_feedback_trial import prepare


HELDOUT_CASES = {
    "check": [(1, 4294967295), (31, 307), (43, 311)],
    "bench": [(353, 313), (408, 317)],
    "integration": [(149, 331), (217, 337)],
}


def complete(run_dir: Path) -> dict[str, Any]:
    run_dir = run_dir.resolve(strict=True)
    protocol_path = run_dir / "protocol.json"
    search_path = run_dir / "search_results.json"
    receipts_path = run_dir / "receipts.sqlite3"
    for required in (protocol_path, search_path, receipts_path):
        if not required.is_file():
            raise FileNotFoundError(f"required experiment artifact is missing: {required}")

    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("experiment") != "dynamic-edit-scope-vs-fixed-scope":
        raise ValueError("run directory is not a registered dynamic-scope experiment")
    if protocol.get("heldout_cases") != json.loads(json.dumps(HELDOUT_CASES)):
        raise ValueError("holdout cases differ from the protocol; refusing to score")
    if (run_dir / "results.json").exists():
        raise FileExistsError("results.json already exists; refusing to overwrite results")

    search = json.loads(search_path.read_text(encoding="utf-8"))
    declared_arms = tuple(protocol["arm_names"])
    declared_seeds = tuple(protocol["seeds"])
    expected_ids = {f"{arm}-s{seed}" for arm in declared_arms for seed in declared_seeds}
    if set(search) != expected_ids:
        raise ValueError("search result run/seed matrix does not match protocol")

    selected: dict[str, dict[str, Any]] = {}
    selected_artifacts: dict[str, tuple[str, Path]] = {}
    for run_id in sorted(expected_ids):
        row = search[run_id]
        best = row.get("best_search_candidate")
        if best is None:
            selected[run_id] = {"label": "parent", "artifact": "parent"}
            continue
        label = str(best["label"])
        root = run_dir / label
        if not root.is_dir():
            raise FileNotFoundError(f"selected search artifact is missing: {label}")
        actual_digest = artifact_digest(root)
        if actual_digest != best.get("artifact"):
            raise ValueError(f"selected artifact digest mismatch: {label}")
        selected[run_id] = {"label": label, "artifact": actual_digest}
        selected_artifacts.setdefault(actual_digest, (label, root))

    holdout_root = run_dir / "heldout-oracle-completed"
    if holdout_root.exists():
        raise FileExistsError(
            "heldout-oracle-completed already exists; preserving it rather than "
            "overwriting a possibly partial audit"
        )
    evaluator = prepare(
        holdout_root,
        HELDOUT_CASES,
        30,
        trusted_baseline_source=PARENT,
    )
    store = SQLiteResearchStore(receipts_path)

    parent_root = run_dir / "parent-holdout-completed"
    if parent_root.exists():
        raise FileExistsError(f"refusing to overwrite existing artifact directory: {parent_root}")
    parent_root.mkdir()
    (parent_root / "kernel.c").write_text(PARENT, encoding="utf-8")
    parent_card = _card(evaluator, parent_root, "parent-holdout", store)
    if not parent_card.get("eligible"):
        raise RuntimeError(f"trusted parent failed holdout evaluator: {parent_card}")

    cards: dict[str, dict[str, Any]] = {"parent": parent_card}
    for digest, (label, root) in sorted(selected_artifacts.items()):
        card = _card(evaluator, root, "holdout-" + label, store)
        if card.get("artifact") != digest:
            raise ValueError(f"holdout evaluator receipt is not bound to selected artifact {label}")
        cards[digest] = card
        print(
            f"holdout {label}: speedup={card.get('speedup')} "
            f"CI={card.get('ci')} tile={card.get('explicit_ij_tiling')}",
            flush=True,
        )

    per_seed: dict[str, dict[str, Any]] = {}
    for run_id, choice in selected.items():
        card = cards[choice["artifact"]]
        success = _positive(card)
        per_seed[run_id] = {
            "chosen": choice,
            "heldout": card,
            "heldout_success": success,
            "heldout_verified_tile_fast": bool(
                success and card.get("explicit_ij_tiling")
            ),
            "search_success": bool(
                choice["artifact"] != "parent"
                and search[run_id]["best_search_candidate"].get("explicit_ij_tiling")
                and _positive(search[run_id]["best_search_candidate"])
            ),
        }

    summary: dict[str, Any] = {
        "analysis": "dynamic-scope-confirmatory-search-plus-blind-holdout-v1",
        "protocol_sha256": "sha256:" + hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        "search_results_sha256": "sha256:" + hashlib.sha256(search_path.read_bytes()).hexdigest(),
        "scheduled_attempts": len(expected_ids) * int(protocol["candidate_calls_per_arm_seed"]),
        "unique_selected_artifacts": len(selected_artifacts),
        "holdout_evaluations": len(selected_artifacts) + 1,
        "arms": list(declared_arms),
        "per_seed": per_seed,
        "parent_holdout": parent_card,
        "holdout_cases": HELDOUT_CASES,
        "holdout_repetitions": 30,
        "independent_audit_scope": (
            "fixed unseen differential cases and paired timing; finite testing, "
            "not a whole-program equivalence proof"
        ),
    }
    summary["arm_summary"] = {}
    for arm in declared_arms:
        run_ids = [f"{arm}-s{seed}" for seed in declared_seeds]
        attempt_rows = [
            attempt
            for run_id in run_ids
            for attempt in search[run_id]["attempts"]
        ]
        audited = [per_seed[run_id] for run_id in run_ids]
        summary["arm_summary"][arm] = {
            "runs": len(run_ids),
            "scheduled_proposals": len(attempt_rows),
            "scope_admitted": sum(
                attempt["scope_status"] == "admitted" for attempt in attempt_rows
            ),
            "scope_violations": sum(
                attempt["scope_status"] == "violation" for attempt in attempt_rows
            ),
            "proposal_failures": sum(
                attempt.get("generation_error") is not None for attempt in attempt_rows
            ),
            "public_eligible_candidates": sum(
                bool(attempt.get("candidate") and attempt["candidate"].get("eligible"))
                for attempt in attempt_rows
            ),
            "explicit_tile_proposals": sum(
                bool(attempt.get("explicit_ij_tiling")) for attempt in attempt_rows
            ),
            "unique_selected_artifacts": len(
                {
                    per_seed[run_id]["chosen"]["artifact"]
                    for run_id in run_ids
                    if per_seed[run_id]["chosen"]["artifact"] != "parent"
                }
            ),
            "blind_holdout_verified_fast_runs": sum(
                item["heldout_success"] for item in audited
            ),
            "blind_holdout_verified_tile_fast_runs": sum(
                item["heldout_verified_tile_fast"] for item in audited
            ),
            "completion_tokens": sum(
                int(attempt.get("tokens", {}).get("completion_tokens", 0))
                for attempt in attempt_rows
            ),
            "selected_tile_runs": sum(
                bool(
                    item["chosen"]["artifact"] != "parent"
                    and _has_explicit_ij_tiling(
                        (run_dir / item["chosen"]["label"] / "kernel.c").read_text(
                            encoding="utf-8"
                        )
                    )
                )
                for item in audited
            ),
        }

    write_json(run_dir / "results.json", summary)
    store.append_event("feedback", "blind_holdout_summary", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    report = complete(args.run_dir)
    print(json.dumps(report["arm_summary"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
