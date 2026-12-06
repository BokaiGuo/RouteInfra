#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Re-run the fixed retention horizon with shorter cold pressure requests."""

from pathlib import Path

import run_sglang_retention_horizon as horizon
from run_sglang_retention_externality import ORDERS, dump

LENGTHS = (1968, 2000)
CYCLES, BLOCKS = 4, 2
PRESSURE_LENGTHS = tuple((1280 - 64 * cycle, 1248 - 64 * cycle) for cycle in range(CYCLES))
ROOT_BASE = 63000


def schedule(length, root):
    """Keep the four-window intervention; reduce only cold pressure prompt sizes."""
    yield "prime", root, length
    for cycle, (pressure_a, pressure_b) in enumerate(PRESSURE_LENGTHS):
        yield f"{cycle}/pressure_a", root + 1 + 2 * cycle, pressure_a
        yield f"{cycle}/pressure_b", root + 2 + 2 * cycle, pressure_b
        yield f"{cycle}/peer", root + 2 + 2 * cycle, pressure_b
        yield f"{cycle}/target", root, length


def collect(port, out, process, selector, *, profile=False):
    rows, windows = {}, {}
    lengths = LENGTHS[::-1] if process % 2 else LENGTHS
    for length in lengths:
        for block in range(1 if profile else BLOCKS):
            order = ORDERS[(process + block) % 2]
            arms = order[:2] if profile else order
            for i, arm in enumerate(arms):
                root = ROOT_BASE + 100 * process + 20 * block + 4 * LENGTHS.index(length)
                key = f"{length}/{block}/{i}"
                row = horizon.replay(port, selector, length, arm, root)
                rows[key] = row
                if profile:
                    windows.update({
                        f"{key}/{phase}": request
                        for phase, request in row["steps"].items()
                        if phase != "prime"
                    })
                dump(out / "workflows.json", rows)
    if profile:
        dump(out / "requests.json", windows)
    return (rows, windows) if profile else rows


def main():
    # Reuse the established server lifecycle, profiler audit, scoring gate and
    # report format; change only the fresh inputs and pressure schedule.
    horizon.LENGTHS = LENGTHS
    horizon.CYCLES = CYCLES
    horizon.BLOCKS = BLOCKS
    horizon.schedule = schedule
    horizon.collect = collect
    horizon.main()


if __name__ == "__main__":
    main()
