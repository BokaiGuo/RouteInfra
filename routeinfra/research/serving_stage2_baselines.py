# SPDX-License-Identifier: Apache-2.0
"""Calibration-only baselines for the stage-2 serving controller."""

from dataclasses import dataclass
import math

import numpy as np

from .serving_probe_policy import Decision, KEEP
from .serving_stage2 import PROBE_1, PROBE_2, View


@dataclass(frozen=True)
class RuleTree:
    """Frozen payback thresholds and probe values, calibrated outside holdout."""

    # (action, diagnostic field, per-workflow savings, transition price)
    actions: tuple[tuple[str, str, float, float], ...]
    probe_value: tuple[float, float]
    threshold: float = .5
    separation: float = .1

    def __post_init__(self):
        if (not 0 <= self.threshold <= 1 or not 0 <= self.separation <= 1
                or len(self.probe_value) != 2 or any(not math.isfinite(v) or v < 0 for v in self.probe_value)
                or any(not a or a == KEEP or not field or not math.isfinite(g) or not math.isfinite(c)
                       or c < 0 for a, field, g, c in self.actions)
                or len({row[0] for row in self.actions}) != len(self.actions)):
            raise ValueError("invalid rule calibration")

    async def __call__(self, view: View) -> Decision:
        remaining = max(0, view.baseline.get("remaining_workflows", 0))
        metrics = dict(view.baseline)
        for probe in (PROBE_1, PROBE_2):
            metrics.update(view.observations.get(probe) or {})
        candidates = [(metrics.get(field, -1), key, remaining * gain - cost)
                      for key, field, gain, cost in self.actions if key in view.allowed]
        ranked = sorted((row for row in candidates if row[2] > 0), reverse=True)
        if ranked:
            signal, key, value = ranked[0]
            rival = ranked[1][0] if len(ranked) > 1 else -1
            if signal >= self.threshold and signal - rival > self.separation:
                return Decision("action", key, value)
        upside = max((row[2] for row in candidates), default=0)
        values = [(min(upside, value) - view.probes[key].price, key)
                  for key, value in zip((PROBE_1, PROBE_2), self.probe_value, strict=True)
                  if key in view.probes]
        if values:
            value, key = max(values)
            if value > 0:
                return Decision("probe", key, value)
        return Decision("action", KEEP, 0)


@dataclass(frozen=True)
class BanditRow:
    family: str
    kind: str
    key: str
    features: tuple[float, ...]
    # Includes deployment and subsequent measurement costs, excludes this
    # arm's own probe price (subtracted at choice time).
    reward: float


@dataclass(frozen=True)
class StateEncoder:
    baseline_keys: tuple[str, ...]
    observation_keys: tuple[tuple[str, str], ...]

    def __call__(self, view: View) -> tuple[float, ...]:
        features = [*view.context, view.remaining_s]
        for key in self.baseline_keys:
            features.extend((view.baseline.get(key, 0), float(key in view.baseline)))
        for probe in (PROBE_1, PROBE_2):
            features.extend((float(probe in view.observations), float(view.observations.get(probe) is not None)))
        for probe, key in self.observation_keys:
            obs = view.observations.get(probe) or {}
            features.extend((obs.get(key, 0), float(key in obs)))
        return tuple(features)


class StateAwareLinUCB:
    """Disjoint ridge/UCB with frozen evaluation and distinct-family support."""

    def __init__(self, rows: tuple[BanditRow, ...], encoder: StateEncoder, *,
                 alpha: float = .25, ridge: float = 1, min_families: int = 3):
        if (not rows or not rows[0].features or not math.isfinite(alpha) or alpha < 0
                or not math.isfinite(ridge) or ridge <= 0 or min_families < 1):
            raise ValueError("invalid bandit calibration")
        dimension = len(rows[0].features)
        if any(not r.family or not r.key or r.key == KEEP or r.kind not in ("probe", "action")
               or (r.kind == "probe" and r.key not in (PROBE_1, PROBE_2))
               or len(r.features) != dimension
               or any(not math.isfinite(v) for v in (*r.features, r.reward)) for r in rows):
            raise ValueError("invalid bandit row")
        self.encoder, self.alpha = encoder, alpha
        self.families = frozenset(r.family for r in rows)
        x = np.array([r.features for r in rows], dtype=float)
        counts = {}
        for row in rows:
            counts[row.family] = counts.get(row.family, 0) + 1
        weights = [1 / counts[row.family] for row in rows]
        self.center = np.average(x, axis=0, weights=weights)
        self.scale = np.sqrt(np.average((x - self.center) ** 2, axis=0, weights=weights))
        self.scale[self.scale == 0] = 1
        self.models = {}
        for arm in sorted({(r.kind, r.key) for r in rows}):
            examples = [r for r in rows if (r.kind, r.key) == arm]
            counts = {}
            for row in examples:
                counts[row.family] = counts.get(row.family, 0) + 1
            if len(counts) < min_families:
                continue
            design = np.array([self._vector(r.features) for r in examples])
            weights = np.array([1 / counts[r.family] for r in examples])
            gram = ridge * np.eye(dimension + 1) + design.T @ (weights[:, None] * design)
            b = design.T @ (weights * np.array([r.reward for r in examples]))
            self.models[arm] = (np.linalg.solve(gram, b), np.linalg.solve(gram, np.eye(dimension + 1)))

    def _vector(self, features):
        if len(features) != len(self.center) or any(not math.isfinite(v) for v in features):
            raise ValueError("invalid state features")
        return np.r_[1., (np.asarray(features) - self.center) / self.scale]

    async def __call__(self, view: View) -> Decision:
        if view.family in self.families:
            raise ValueError("evaluation family appears in calibration")
        x = self._vector(self.encoder(view))
        best = Decision("action", KEEP, 0)
        for (kind, key), (theta, inv) in self.models.items():
            if kind == "action" and key not in view.allowed or kind == "probe" and key not in view.probes:
                continue
            price = view.probes[key].price if kind == "probe" else 0
            value = float(x @ theta) + self.alpha * math.sqrt(max(0., float(x @ inv @ x))) - price
            if value > best.estimated_value:
                best = Decision(kind, key, value)
        return best
