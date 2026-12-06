# SPDX-License-Identifier: Apache-2.0
"""Frozen, fail-closed crossover audit for state × action × family receipts."""

from dataclasses import dataclass
from math import isfinite
from statistics import median

KEEP, SCHEDULE, KV = "keep", "schedule", "kv"
MENU = (KEEP, SCHEDULE, KV)


@dataclass(frozen=True)
class Cell:
    family: str
    state: str
    action: str
    trial: int
    order: int
    request_digest: str
    output_digest: str
    resume_ms: float
    workflow_ms: float
    off_path_ms: float = 0
    profile: bool = False
    queue_ms: float | None = None
    h2d_bytes: int | None = None
    kernels: int | None = None
    correct: bool = True
    admission: bool = False
    submission_lag_ms: float = 0
    cohort_digest: str = ""

    def __post_init__(self):
        values = (self.resume_ms, self.workflow_ms, self.off_path_ms, self.submission_lag_ms)
        diagnostics = (self.queue_ms, self.h2d_bytes, self.kernels)
        if (not self.family or not self.request_digest or not self.output_digest or not self.cohort_digest
                or self.state not in ("A", "B") or self.action not in MENU
                or type(self.trial) is not int or self.trial < 0 or type(self.order) is not int
                or not 0 <= self.order < len(MENU)
                or any(not isfinite(x) or x < 0 for x in values)
                or (self.profile and any(x is None or not isfinite(x) or x < 0 for x in diagnostics))
                or (not self.profile and any(x is not None for x in diagnostics))):
            raise ValueError("invalid crossover cell")


@dataclass(frozen=True)
class Gate:
    symptom_ms: float = 6
    minimum_net_ms: float = 4.834657
    max_wrong_net_ms: float = 0
    queue_ms: float = 5
    queue_reduction_ms: float = 3
    resume_slo_ms: float = 100
    workflow_slo_ms: float = 1000
    submission_lag_ms: float = 5
    repetitions: int = 3

    def __post_init__(self):
        if (type(self.repetitions) is not int or self.repetitions < 3
                or any(not isfinite(x) or x < 0 for x in (
                    self.symptom_ms, self.minimum_net_ms, self.max_wrong_net_ms, self.queue_ms,
                    self.queue_reduction_ms, self.resume_slo_ms, self.workflow_slo_ms,
                    self.submission_lag_ms,
                ))):
            raise ValueError("invalid frozen thresholds")


def assess_crossover(rows, *, families, gate=Gate()):
    """Keep all predeclared families, including missing cells and hard failures."""
    families = tuple(families)
    if not families or len(set(families)) != len(families):
        raise ValueError("duplicate or empty family menu")
    by_key = {}
    for row in rows:
        key = (row.family, row.profile, row.state, row.action, row.trial)
        if key in by_key or row.family not in families or row.trial >= gate.repetitions:
            raise ValueError(f"duplicate or unregistered cell: {key}")
        by_key[key] = row
    results = {}
    for family in families:
        expected = [(family, p, s, a, i) for p in (False, True) for s in ("A", "B")
                    for a in MENU for i in range(gate.repetitions)]
        missing = [key[1:] for key in expected if key not in by_key]
        if missing:
            results[family] = {"eligible": False, "missing": missing}
            continue

        def get(state, action, trial, profile=False):
            return by_key[family, profile, state, action, trial]

        checks = {"balanced": True, "valid": True, "mechanism": True, "symptom": True}
        gains = {s: {a: [] for a in MENU[1:]} for s in ("A", "B")}
        gaps = []
        for s in ("A", "B"):
            for action in MENU:
                orders = [get(s, action, i).order for i in range(gate.repetitions)]
                checks["balanced"] &= set(orders) == set(range(len(MENU)))
            for i in range(gate.repetitions):
                measured = [get(s, a, i) for a in MENU]
                profiled = [get(s, a, i, True) for a in MENU]
                checks["balanced"] &= len({x.order for x in measured}) == len(MENU)
                for cohort in (measured, profiled):
                    checks["valid"] &= (
                        len({x.request_digest for x in cohort}) == len({x.output_digest for x in cohort})
                        == len({x.cohort_digest for x in cohort}) == 1
                        and all(x.correct and x.submission_lag_ms <= gate.submission_lag_ms for x in cohort)
                    )
                checks["valid"] &= all(
                    (x.request_digest, x.output_digest, x.cohort_digest)
                    == (y.request_digest, y.output_digest, y.cohort_digest)
                    for x, y in zip(measured, profiled, strict=True)
                )
                checks["valid"] &= all(x.resume_ms <= gate.resume_slo_ms
                                       and x.workflow_ms <= gate.workflow_slo_ms for x in measured)
                base, schedule, kv = profiled
                checks["mechanism"] &= all(x.kernels > 0 for x in profiled)
                if s == "A":
                    checks["mechanism"] &= (base.admission and schedule.admission and kv.admission
                                             and all(x.h2d_bytes == 0 for x in profiled)
                                             and min(base.queue_ms, kv.queue_ms) >= gate.queue_ms
                                             and base.queue_ms - schedule.queue_ms >= gate.queue_reduction_ms)
                else:
                    checks["mechanism"] &= (min(base.h2d_bytes, schedule.h2d_bytes) > 0 and kv.h2d_bytes == 0
                                             and max(x.queue_ms for x in profiled) < gate.queue_ms)
                for child in measured[1:]:
                    gains[s][child.action].append(measured[0].workflow_ms - child.workflow_ms - child.off_path_ms)
        for i in range(gate.repetitions):
            checks["valid"] &= (get("A", KEEP, i).request_digest == get("B", KEEP, i).request_digest
                                and get("A", KEEP, i).output_digest == get("B", KEEP, i).output_digest)
        baseline = {s: sorted(get(s, KEEP, i).resume_ms for i in range(gate.repetitions)) for s in ("A", "B")}
        gaps = [abs(a - b) for a, b in zip(baseline["A"], baseline["B"], strict=True)]
        checks["symptom"] = max(gaps) <= gate.symptom_ms
        checks["orthogonal"] = all(
            min(gains[s][right]) > gate.minimum_net_ms and max(gains[s][wrong]) <= gate.max_wrong_net_ms
            for s, right, wrong in (("A", SCHEDULE, KV), ("B", KV, SCHEDULE))
        )
        results[family] = {"eligible": all(checks.values()), "checks": checks, "baseline_ms": baseline,
                           "sorted_gaps_ms": gaps, "paired_net_ms": gains,
                           "median_net_ms": {s: {a: median(v) for a, v in by_action.items()}
                                             for s, by_action in gains.items()}}
    return {"families": results, "eligible": all(r["eligible"] for r in results.values())}
