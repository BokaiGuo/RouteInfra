# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from scripts.evolve_dynamic_scope_trial import _has_explicit_ij_tiling


TILED = """
void gemm(unsigned n, const uint32_t *restrict a, const uint32_t *restrict b,
          uint32_t *restrict c) {
    for (unsigned ii = 0; ii < n; ii += 16)
        for (unsigned jj = 0; jj < n; jj += 16)
            for (unsigned i = ii; i < n && i < ii + 16; ++i)
                for (unsigned j = jj; j < n && j < jj + 16; ++j)
                    for (unsigned k = 0; k < n; ++k)
                        c[i*n+j] += a[i*n+k] * b[k*n+j];
}
"""


def test_tiling_recognizer_requires_outer_tiles_and_bounded_point_loops():
    assert _has_explicit_ij_tiling(TILED)
    assert not _has_explicit_ij_tiling(TILED.replace("ii += 16", "++ii"))
    assert not _has_explicit_ij_tiling(TILED.replace("i < ii + 16", "i < n"))
    assert not _has_explicit_ij_tiling(TILED.replace("b[k*n+j]", "b[j*n+k]"))


def test_tiling_recognizer_accepts_constant_symbol_and_k_blocking():
    source = """
void gemm(unsigned n, const uint32_t *restrict a, const uint32_t *restrict b,
          uint32_t *restrict c) {
    const unsigned tile_size = 16;
    for (unsigned ii = 0; ii < n; ii += tile_size)
        for (unsigned jj = 0; jj < n; jj += tile_size)
            for (unsigned kk = 0; kk < n; kk += tile_size) {
                for (unsigned i = ii; i < ii + tile_size && i < n; ++i)
                    for (unsigned j = jj; j < jj + tile_size && j < n; ++j) {
                        uint32_t sum = c[i*n+j];
                        for (unsigned k = kk; k < kk + tile_size && k < n; ++k)
                            sum += a[i*n+k] * b[k*n+j];
                        c[i*n+j] = sum;
                    }
            }
}
"""

    assert _has_explicit_ij_tiling(source)
