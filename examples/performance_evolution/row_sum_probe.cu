// SPDX-License-Identifier: Apache-2.0
// Resident worker for exact row sums modulo 2^32.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Default remains the archived modular-sum workload.
__device__ static uint32_t combine(uint32_t a, uint32_t b) {
#ifdef ROUTEINFRA_ROW_MAX
    return a > b ? a : b;
#else
    return a + b;
#endif
}

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template<int Block, bool Shuffle>
__global__ void row_sum(const uint32_t* src, uint32_t* dst, int n) {
    __shared__ uint32_t scratch[Block];
    const int t = threadIdx.x, row = blockIdx.x;
    uint32_t sum = 0;
    for (int j = t; j < n; j += Block) sum = combine(sum, src[row * n + j]);
    if constexpr (Shuffle) {
        for (int offset = 16; offset; offset >>= 1)
            sum = combine(sum, __shfl_down_sync(0xffffffff, sum, offset));
        if constexpr (Block > 32) {
            if (t % 32 == 0) scratch[t / 32] = sum;
            __syncthreads();
            if (t >= 32) return;
            sum = t < Block / 32 ? scratch[t] : 0;
            for (int offset = 16; offset; offset >>= 1)
                sum = combine(sum, __shfl_down_sync(0xffffffff, sum, offset));
        }
    } else {
        scratch[t] = sum;
        __syncthreads();
        for (int step = Block / 2; step; step >>= 1) {
            if (t < step) scratch[t] = combine(scratch[t], scratch[t + step]);
            __syncthreads();
        }
        sum = scratch[0];
    }
    if (t == 0) dst[row] = sum;
}

static void launch(int kind, int block, const uint32_t* src, uint32_t* dst, int n) {
    if (kind == 1) row_sum<128, false><<<n, 128>>>(src, dst, n);
    else if (block == 32) row_sum<32, true><<<n, 32>>>(src, dst, n);
    else if (block == 128) row_sum<128, true><<<n, 128>>>(src, dst, n);
    else row_sum<256, true><<<n, 256>>>(src, dst, n);
}

struct Workspace {
    int n = 0;
    uint32_t *src = nullptr, *dst = nullptr;
    cudaEvent_t start{}, stop{};
    std::vector<uint32_t> expected, actual;

    Workspace() {
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&stop));
    }

    void prepare(int size) {
        if (size == n) return;
        check(cudaFree(src));
        check(cudaFree(dst));
        n = size;
        std::vector<uint32_t> host(size_t(n) * n);
        expected.assign(n, 0);
        actual.resize(n);
        uint32_t state = 0x12983ab7u ^ uint32_t(n);
        for (int row = 0; row < n; ++row)
            for (int col = 0; col < n; ++col) {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                host[size_t(row) * n + col] = state;
#ifdef ROUTEINFRA_ROW_MAX
                if (state > expected[row]) expected[row] = state;
#else
                expected[row] += state;
#endif
            }
        const size_t bytes = host.size() * sizeof(uint32_t);
        check(cudaMalloc(&src, bytes));
        check(cudaMalloc(&dst, size_t(n) * sizeof(uint32_t)));
        check(cudaMemcpy(src, host.data(), bytes, cudaMemcpyHostToDevice));
    }

    ~Workspace() {
        check(cudaFree(src));
        check(cudaFree(dst));
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(stop));
    }

    int sample(int kind, int block, int size) {
        if (size < 1 || size > 4096 || !((kind == 1 && block == 128)
            || (kind == 2 && (block == 32 || block == 128 || block == 256)))) return 2;
        prepare(size);
        check(cudaMemset(dst, 0, size_t(n) * sizeof(uint32_t)));
        for (int i = 0; i < 16; ++i) launch(kind, block, src, dst, n);
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        check(cudaEventRecord(start));
        constexpr int repeats = 128;
        for (int i = 0; i < repeats; ++i) launch(kind, block, src, dst, n);
        check(cudaGetLastError());
        check(cudaEventRecord(stop));
        check(cudaEventSynchronize(stop));
        float ms = 0;
        check(cudaEventElapsedTime(&ms, start, stop));
        check(cudaMemcpy(actual.data(), dst, size_t(n) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (actual != expected) return 3;
        std::printf("{\"status\":\"pass\",\"n\":%d,\"time_us\":%.9f}\n", n, 1000.0 * ms / repeats);
        return 0;
    }
};

int main(int argc, char** argv) {
    Workspace ws;
    if (argc == 4) return ws.sample(std::atoi(argv[1]), std::atoi(argv[2]), std::atoi(argv[3]));
    if (argc != 2 || std::strcmp(argv[1], "--serve") != 0) return 2;
    std::puts("{\"ready\":true}");
    std::fflush(stdout);
    char line[128], extra;
    int kind, block, n;
    while (std::fgets(line, sizeof(line), stdin)) {
        if (!std::strchr(line, '\n') ||
            std::sscanf(line, "%d %d %d %c", &kind, &block, &n, &extra) != 3) return 2;
        if (const int rc = ws.sample(kind, block, n)) return rc;
        std::fflush(stdout);
    }
}
