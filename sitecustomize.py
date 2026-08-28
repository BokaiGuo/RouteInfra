# SPDX-License-Identifier: Apache-2.0
"""Optional local monkeypatches loaded automatically by Python site initialization."""

from __future__ import annotations

import os
import sys
import traceback


def _enabled() -> bool:
    raw = str(os.getenv("ROUTEINFRA_VLLM_FRONTDOOR_TRACE", "0")).strip().lower()
    return raw not in {"", "0", "false", "no"}


if _enabled():
    try:
        from routeinfra.debug.vllm_frontdoor_trace import install

        install()
    except Exception:
        traceback.print_exc(file=sys.stderr)
