# SPDX-License-Identifier: Apache-2.0
"""Re-score archived uninstrumented SGLang crossover cells; never claim a live fork."""

import argparse
import hashlib
import json
from pathlib import Path

from routeinfra.research.decision_evolution import (
    HOLD, Choice, Cost, Kind, Outcome, Snapshot, Utility, Workflow, counterfactual_matrix,
)


def audit(raw, *, deadline_ms, weights):
    utility = Utility(*weights)
    actions = {"keep": HOLD, **{k: Choice(Kind.ACT, k) for k in ("schedule", "kv")}}
    rows, sources = [], {}
    for cell in raw:
        if cell["profile"]:
            continue
        family, state, trial = (cell[k] for k in ("family", "state", "trial"))
        # Including the cohort digest prevents a mismatched arm from being
        # silently treated as the same parent; incomplete groups fail below.
        cohort = cell["cohort_digest"]
        if not isinstance(cohort, str) or not cohort:
            raise ValueError("missing replay cohort digest")
        parent = json.dumps([family, state, trial, cohort], separators=(",", ":"))
        digest = hashlib.sha256(parent.encode()).hexdigest()
        sources[digest] = {"family": family, "state": state, "trial": trial,
                           "cohort_digest": cohort}
        off_path_s = cell["off_path_ms"] / 1e3
        rows.append((
            Snapshot(digest, str(family), ()), actions[cell["action"]],
            Outcome((Workflow(cohort, cell["workflow_ms"] / 1e3, deadline_ms / 1e3,
                              cell["correct"]),), Cost(off_path_s, off_path_s)),
        ))
    matrix = counterfactual_matrix(rows, actions.values(), utility=utility)
    return {"scope": "reanalysis", "causal_fork_attested": False,
            "unit": "archived crossover cell; not individual workflow P99",
            "deadline_ms": deadline_ms, "utility_weights": utility.__dict__,
            "states": [{"parent_digest": digest, **sources[digest], "actions": {
                choice.key or "keep": {k: v for k, v in cell.items() if k != "outcome"}
                for choice, cell in group["cells"].items()
            }} for digest, group in sorted(matrix.items())]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cells", type=Path)
    p.add_argument("--deadline-ms", type=float, required=True)
    p.add_argument("--weights", type=float, nargs=6, required=True,
                   metavar="WEIGHT", help="completion latency miss failure GPU token (in that order)")
    args = p.parse_args()
    try:
        raw = args.cells.read_bytes()
        report = audit(json.loads(raw), deadline_ms=args.deadline_ms, weights=args.weights)
    except (KeyError, ValueError, OSError, TypeError) as exc:
        p.error(str(exc))
    print(json.dumps({"input_sha256": hashlib.sha256(raw).hexdigest(), **report}, indent=2))


if __name__ == "__main__":
    main()
