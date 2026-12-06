# SPDX-License-Identifier: Apache-2.0
"""Matched-seed audit for the four kernel-evolution hypotheses."""

import argparse
import json
from math import fsum, isfinite
from pathlib import Path


ARMS = {
    "H1": ("binary", "counterexample"),
    "H2": ("hardware_only", "symbolic_only", "dual"),
    "H3": ("greedy", "map_elites"),
    "H4": ("without_stepping_stones", "with_stepping_stones"),
}


def audit(rows, hypothesis, *, threshold=1.5, min_seeds=10):
    """Audit frozen confirmatory records. Each unsuccessful proposal occupies a slot.

    Each row names a task, seed, arm, protocol digest and proposal count budget,
    and contains one independent adjudication per proposal in execution order.
    The common adjudicator must be blind to arm and hidden from search.
    """
    arms = ARMS[hypothesis]
    if not isfinite(threshold) or threshold <= 1 or type(min_seeds) is not int or min_seeds < 1:
        raise ValueError("invalid audit protocol")
    groups = {}
    for row in rows:
        task, seed, arm, protocol, budget, proposals = (
            row[k] for k in ("task", "seed", "arm", "protocol_digest", "budget", "proposals")
        )
        if (not task or type(seed) is not int or arm not in arms or not protocol
                or type(budget) is not int or budget <= 0 or len(proposals) != budget):
            raise ValueError("invalid or underfilled ablation row")
        group = groups.setdefault((task, seed), (protocol, budget, {}))
        if group[:2] != (protocol, budget) or arm in group[2]:
            raise ValueError("duplicate arm or unmatched protocol/budget")
        hits, costs, digests = [], [], set()
        for i, proposal in enumerate(proposals, 1):
            correct, speedup, cost = (proposal[k] for k in ("correct", "speedup", "wall_s"))
            if (type(correct) is not bool or not isfinite(cost) or cost < 0
                    or (speedup is not None and (not isfinite(speedup) or speedup <= 0))
                    or (correct and speedup is None)):
                raise ValueError("invalid independent adjudication")
            costs.append(cost)
            if correct and speedup >= threshold:
                digest = proposal.get("candidate_digest")
                if not digest:
                    raise ValueError("verified result missing candidate digest")
                if digest not in digests:
                    hits.append(i)
                    digests.add(digest)
        group[2][arm] = {
            "hit": bool(hits), "verified_fast": len(hits),
            "first_hit": hits[0] if hits else None, "wall_s": fsum(costs),
        }
    if not groups or any(set(group[2]) != set(arms) for group in groups.values()):
        raise ValueError("missing matched ablation arms")
    seed_counts = {}
    for task, _ in groups:
        seed_counts[task] = seed_counts.get(task, 0) + 1
    if min(seed_counts.values()) < min_seeds:
        raise ValueError("insufficient paired seeds")
    return {"hypothesis": hypothesis, "threshold": threshold, "seeds_by_task": seed_counts,
            "pairs": [{"task": task, "seed": seed, "protocol_digest": group[0],
                       "budget": group[1], "arms": group[2]}
                      for (task, seed), group in sorted(groups.items())]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hypothesis", choices=ARMS)
    parser.add_argument("records", type=Path, help="JSON list of independently adjudicated rows")
    parser.add_argument("--threshold", type=float, default=1.5)
    args = parser.parse_args()
    try:
        result = audit(json.loads(args.records.read_text()), args.hypothesis, threshold=args.threshold)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
