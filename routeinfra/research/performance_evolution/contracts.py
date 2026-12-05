# SPDX-License-Identifier: Apache-2.0
"""Versioned primitives for evidence-scoped optimization research."""

from __future__ import annotations

from enum import Enum


class SymbolicStatus(str, Enum):
    """A verifier outcome; non-proof outcomes are deliberately not booleans."""

    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"
    TIMEOUT = "timeout"
    UNSUPPORTED = "unsupported"
    NOT_APPLICABLE = "not_applicable"


class AssuranceLane(str, Enum):
    """Separates proof-scoped candidates from empirical-only candidates."""

    FORMAL = "formal"
    EMPIRICAL = "empirical"
