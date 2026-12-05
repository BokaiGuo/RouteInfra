#include <stdint.h>

/* Row-major unsigned matrix product. C is zeroed by the caller. */
void gemm(unsigned n, const uint32_t *restrict a, const uint32_t *restrict b,
          uint32_t *restrict c) {
    for (unsigned i = 0; i < n; ++i)
        for (unsigned j = 0; j < n; ++j)
            for (unsigned k = 0; k < n; ++k)
                c[i*n+j] += a[i*n+k] * b[k*n+j];
}
