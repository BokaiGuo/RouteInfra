# SPDX-License-Identifier: Apache-2.0
"""Restricted affine RAW-dependence checker for static 2-D loop nests.

This is a schedule-legality MVP, not a general MLIR parser or whole-program
equivalence prover. It accepts two constant-bound loops, one affine.load and
one affine.store, with unit-coefficient indices and constant offsets. If the
stored SSA value differs from the loaded value, only an identical read/write
index map is accepted; this models a pointwise update for dependence checking,
not the arithmetic semantics of the update.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


class AffineParseError(ValueError):
    """The input is outside the explicitly supported affine subset."""


@dataclass(frozen=True)
class AffineKernel:
    loop_vars: tuple[str, str]
    lower_bounds: tuple[int, int]
    upper_bounds: tuple[int, int]
    shape: tuple[int, int]
    buffer: str
    read_indices: tuple[dict[str, int], dict[str, int]]
    write_indices: tuple[dict[str, int], dict[str, int]]


_LOOP = re.compile(
    r"affine\.for\s+%([A-Za-z_]\w*)\s*=\s*(-?\d+)\s+to\s+(-?\d+)\s*\{"
)
_MEMREF = re.compile(r"memref<(\d+)x(\d+)x(?:i\d+|f\d+)>")
_LOAD = re.compile(
    r"%([A-Za-z_]\w*)\s*=\s*affine\.load\s+%([A-Za-z_]\w*)"
    r"\[\s*([^\]]+)\s*\]\s*:\s*memref<[^>]+>"
)
_STORE = re.compile(
    r"affine\.store\s+%([A-Za-z_]\w*)\s*,\s*%([A-Za-z_]\w*)"
    r"\[\s*([^\]]+)\s*\]\s*:\s*memref<[^>]+>"
)
_INDEX = re.compile(r"\s*(%?[A-Za-z_]\w*)(?:\s*([+-])\s*(\d+))?\s*")


def _parse_index(text: str, loop_vars: tuple[str, str]) -> dict[str, int]:
    match = _INDEX.fullmatch(text)
    if not match:
        raise AffineParseError(f"unsupported affine index expression: {text.strip()}")
    variable, sign, offset = match.groups()
    variable = variable.removeprefix("%")
    if variable not in loop_vars:
        raise AffineParseError(f"unsupported affine symbol: {variable}")
    result = {variable: 1}
    if sign:
        result["constant"] = int(offset) * (1 if sign == "+" else -1)
    return result


def _index_bounds(
    expression: dict[str, int], loop_vars: tuple[str, str],
    lower: tuple[int, int], upper: tuple[int, int],
) -> tuple[int, int]:
    minimum = maximum = expression.get("constant", 0)
    for variable, lo, hi in zip(loop_vars, lower, upper, strict=True):
        coefficient = expression.get(variable, 0)
        minimum += coefficient * lo
        maximum += coefficient * (hi - 1)
    return minimum, maximum


def parse_affine_kernel(text: str) -> AffineKernel:
    loops = tuple(_LOOP.finditer(text))
    if len(loops) != 2:
        raise AffineParseError("supported input requires exactly two constant-bound affine.for loops")
    names = tuple(match.group(1) for match in loops)
    if names[0] == names[1]:
        raise AffineParseError("loop induction variable names must be distinct")
    lower = tuple(int(match.group(2)) for match in loops)
    upper = tuple(int(match.group(3)) for match in loops)
    if any(lo >= hi for lo, hi in zip(lower, upper, strict=True)):
        raise AffineParseError("loop bounds must be non-empty increasing intervals")
    loads = tuple(_LOAD.finditer(text))
    stores = tuple(_STORE.finditer(text))
    if len(loads) != 1 or len(stores) != 1:
        raise AffineParseError("supported input requires exactly one affine.load and one affine.store")
    load, store = loads[0], stores[0]
    if load.group(2) != store.group(2):
        raise AffineParseError("RAW checker requires one in-place buffer")
    shape_match = _MEMREF.search(text)
    if not shape_match:
        raise AffineParseError("expected a static rank-2 integer or float memref")
    shape = (int(shape_match.group(1)), int(shape_match.group(2)))
    read = tuple(_parse_index(item, names) for item in load.group(3).split(","))
    write = tuple(_parse_index(item, names) for item in store.group(3).split(","))
    if len(read) != 2 or len(write) != 2:
        raise AffineParseError("load/store must have exactly two indices")
    if load.group(1) != store.group(1) and read != write:
        raise AffineParseError(
            "a pointwise update with a distinct result SSA value requires identical read/write indices"
        )
    lower_tuple = (lower[0], lower[1])
    upper_tuple = (upper[0], upper[1])
    for indices in (read, write):
        for dimension, expression in enumerate(indices):
            minimum, maximum = _index_bounds(
                expression, names, lower_tuple, upper_tuple
            )
            if minimum < 0 or maximum >= shape[dimension]:
                raise AffineParseError(
                    "unsupported out-of-bounds affine access; bounds must be statically safe"
                )
    return AffineKernel(
        names, lower_tuple, upper_tuple, shape, load.group(2), read, write
    )


def _index_smt(
    expression: dict[str, int], variables: dict[str, str]
) -> str:
    terms = [
        variable if coefficient == 1 else f"(* {coefficient} {variable})"
        for name, coefficient in expression.items()
        if name != "constant" and (variable := variables[name])
    ]
    constant = expression.get("constant", 0)
    terms.extend((str(constant),) if constant else ())
    if not terms:
        return "0"
    if len(terms) == 1:
        return terms[0]
    return f"(+ {' '.join(terms)})"


def _lex_less(schedule: tuple[str, ...]) -> str:
    alternatives: list[str] = []
    equal_prefix: list[str] = []
    for left, right in zip(schedule[::2], schedule[1::2], strict=True):
        less = f"(< {left} {right})"
        alternatives.append(
            less if not equal_prefix else f"(and {' '.join((*equal_prefix, less))})"
        )
        equal_prefix.append(f"(= {left} {right})")
    return f"(or {' '.join(alternatives)})"


def build_raw_legality_obligation(
    kernel: AffineKernel,
    *,
    tile_sizes: tuple[int, int],
    original_loop_order: tuple[str, str] = ("i", "j"),
) -> str:
    """Ask Z3 whether tiling/reordering reverses a baseline RAW dependence.

    The parsed kernel loop order is the proposed schedule order. The baseline
    order must be supplied independently; default ``("i", "j")`` preserves
    the historical contract for existing callers.
    """
    if len(tile_sizes) != 2 or any(size < 1 for size in tile_sizes):
        raise ValueError("tile_sizes must contain two positive integers")
    if (
        len(original_loop_order) != 2
        or set(original_loop_order) != set(kernel.loop_vars)
        or len(set(original_loop_order)) != 2
    ):
        raise ValueError("original_loop_order must be a permutation of parsed loop variables")
    source = {name: f"s_{name}" for name in kernel.loop_vars}
    sink = {name: f"t_{name}" for name in kernel.loop_vars}
    lines = ["(set-option :produce-models true)"]
    lines.extend(f"(declare-const {var} Int)" for var in (*source.values(), *sink.values()))
    constraints: list[str] = []
    for variables in (source, sink):
        for name, lo, hi in zip(
            kernel.loop_vars, kernel.lower_bounds, kernel.upper_bounds, strict=True
        ):
            value = variables[name]
            constraints.extend((f"(<= {lo} {value})", f"(< {value} {hi})"))
    for dimension in range(2):
        write_at_source = _index_smt(kernel.write_indices[dimension], source)
        read_at_sink = _index_smt(kernel.read_indices[dimension], sink)
        constraints.append(f"(= {write_at_source} {read_at_sink})")
    original = tuple(
        item
        for name in original_loop_order
        for item in (source[name], sink[name])
    )
    source_tiles = tuple(
        f"(div (- {source[name]} {lower}) {size})"
        for name, size, lower in zip(
            kernel.loop_vars, tile_sizes, kernel.lower_bounds, strict=True
        )
    )
    source_points = tuple(
        f"(mod (- {source[name]} {lower}) {size})"
        for name, size, lower in zip(
            kernel.loop_vars, tile_sizes, kernel.lower_bounds, strict=True
        )
    )
    sink_tiles = tuple(
        f"(div (- {sink[name]} {lower}) {size})"
        for name, size, lower in zip(
            kernel.loop_vars, tile_sizes, kernel.lower_bounds, strict=True
        )
    )
    sink_points = tuple(
        f"(mod (- {sink[name]} {lower}) {size})"
        for name, size, lower in zip(
            kernel.loop_vars, tile_sizes, kernel.lower_bounds, strict=True
        )
    )
    tiled_source = (*source_tiles, *source_points)
    tiled_sink = (*sink_tiles, *sink_points)
    constraints.extend(
        (
            _lex_less(original),
            _lex_less(
                tuple(
                    item
                    for pair in zip(tiled_sink, tiled_source, strict=True)
                    for item in pair
                )
            ),
        )
    )
    lines.append(f"(assert (and {' '.join(constraints)}))")
    lines.extend(("(check-sat)", "(get-model)"))
    return "\n".join(lines) + "\n"
