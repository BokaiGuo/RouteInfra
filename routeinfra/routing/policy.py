# SPDX-License-Identifier: Apache-2.0
"""Offline ranking and shadow-only contextual bandit policies."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from routeinfra.contracts import RouteRequest
from .planner import RoutingCandidate


FEATURES = ("throughput_tps", "ttft_ms", "tpot_ms", "memory_bytes", "cost", "quality")


@dataclass
class LinearOfflineRanker:
    weights: np.ndarray
    intercept: float = 0.0

    @classmethod
    def fit(
        cls,
        samples: Sequence[tuple[Mapping[str, float], float]],
        *,
        l2: float = 1e-6,
    ) -> "LinearOfflineRanker":
        if not samples:
            raise ValueError("offline ranker requires training samples")
        matrix = np.asarray([[float(features.get(name, 0.0)) for name in FEATURES] for features, _ in samples])
        targets = np.asarray([float(reward) for _, reward in samples])
        design = np.column_stack([np.ones(len(matrix)), matrix])
        regularizer = np.eye(design.shape[1]) * l2
        regularizer[0, 0] = 0.0
        coefficients = np.linalg.solve(design.T @ design + regularizer, design.T @ targets)
        return cls(weights=coefficients[1:], intercept=float(coefficients[0]))

    def score(self, candidate: RoutingCandidate, predicted: dict[str, float], request: RouteRequest) -> float:
        vector = np.asarray([float(predicted.get(name, 0.0)) for name in FEATURES])
        return float(self.intercept + vector @ self.weights)


@dataclass
class ShadowUCBPolicy:
    exploration: float = 1.0
    counts: dict[str, int] = field(default_factory=dict)
    rewards: dict[str, float] = field(default_factory=dict)

    def observe(self, profile_id: str, reward: float) -> None:
        self.counts[profile_id] = self.counts.get(profile_id, 0) + 1
        self.rewards[profile_id] = self.rewards.get(profile_id, 0.0) + float(reward)

    def choose(self, candidates: Sequence[RoutingCandidate], request: RouteRequest) -> RoutingCandidate:
        if not candidates:
            raise ValueError("shadow bandit requires candidates")
        total = max(1, sum(self.counts.values()))

        def score(candidate: RoutingCandidate) -> float:
            action = candidate.profile.profile_id
            count = self.counts.get(action, 0)
            if count == 0:
                return float("inf")
            mean = self.rewards.get(action, 0.0) / count
            return mean + self.exploration * math.sqrt(math.log(total + 1) / count)

        return max(candidates, key=score)
