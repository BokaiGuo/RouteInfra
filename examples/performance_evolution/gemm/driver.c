#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

void gemm(unsigned, const uint32_t *, const uint32_t *, uint32_t *);

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    unsigned n = atoi(argv[1]);
    if (!n || n > 512) return 2;
    uint32_t state = strtoul(argv[2], NULL, 10);
    size_t cells = (size_t)n*n;
    uint32_t *a = malloc(cells*4), *b = malloc(cells*4), *c = calloc(cells, 4);
    if (!a || !b || !c) return 3;
    for (size_t i = 0; i < cells; ++i) {
        state = 1664525u * state + 1013904223u;
        a[i] = state >> 8;
        state = 1664525u * state + 1013904223u;
        b[i] = state >> 8;
    }
    /* Reserved edge-case seed; all ordinary benchmark inputs are unchanged. */
    if (n == 1 && strtoul(argv[2], NULL, 10) == UINT32_MAX) {
        a[0] = UINT32_MAX;
        b[0] = 1;
    }
    gemm(n, a, b, c);
    return fwrite(c, 4, cells, stdout) != cells;
}
