#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Script wrapper for standardized real-evidence benchmark collection."""

from __future__ import annotations

import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from routeinfra.benchmark.real_evidence import main


if __name__ == "__main__":
    raise SystemExit(main())
