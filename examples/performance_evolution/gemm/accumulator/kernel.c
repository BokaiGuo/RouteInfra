#include <stdint.h>

/* Row-major unsigned matrix product. C is zeroed by the caller. */
void gemm(unsigned n, const uint32_t *restrict a, const uint32_t *restrict b,
          uint32_t *restrict c) {
    for (unsigned i = 0; i < n; ++i)
        for (unsigned j = 0; j < n; ++j) {
            uint32_t sum = 0;
            for (unsigned k = 0; k < n; ++k)
                sum += a[i*n+k] * b[k*n+j];
            c[i*n+j] = sum;
        }
}
