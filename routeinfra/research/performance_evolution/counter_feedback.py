# SPDX-License-Identifier: Apache-2.0
"""A descriptive (not causal) comparison of Nsight Compute CSV exports."""

import csv
from io import StringIO
from math import isfinite
from statistics import median


def _metrics(raw: str):
    header = next((i for i, line in enumerate(raw.splitlines())
                   if '"Metric Name"' in line and '"Metric Value"' in line), None)
    if header is None:
        return {}
    metrics = {}
    for row in csv.DictReader(StringIO("\n".join(raw.splitlines()[header:]))):
        kernel, unit, name = (row.get(k) for k in ("Kernel Name", "Metric Unit", "Metric Name"))
        if not kernel or unit is None or not name:
            continue
        try:
            value = float((row.get("Metric Value") or "").replace(",", ""))
        except ValueError:
            continue
        if isfinite(value):
            metrics.setdefault((kernel, name, unit), []).append(value)
    return metrics


def counter_feedback(baseline_csv: str, candidate_csv: str, requested=()) -> dict:
    base, cand = _metrics(baseline_csv), _metrics(candidate_csv)
    requested = set(requested)

    def relevant(key):
        return not requested or key[1] in requested

    common = sorted(k for k in base.keys() & cand.keys() if relevant(k))
    result = {"scope": "descriptive_counter_comparison", "causal": False,
              "status": "comparable" if common else "no_matched_counters",
              "missing": {label: sorted(requested - {k[1] for k in cells})
                          for label, cells in (("baseline", base), ("candidate", cand))},
              "unmatched": [list(k) for k in sorted(base.keys() ^ cand.keys()) if relevant(k)],
              "metrics": []}
    for kernel, name, unit in common:
        before, after = base[kernel, name, unit], cand[kernel, name, unit]
        result["metrics"].append({
            "kernel": kernel, "name": name, "unit": unit,
            "baseline_n": len(before), "candidate_n": len(after),
            "baseline_range": [min(before), max(before)], "candidate_range": [min(after), max(after)],
            "baseline_median": median(before), "candidate_median": median(after),
            "delta": median(after) - median(before),
        })
    return result
