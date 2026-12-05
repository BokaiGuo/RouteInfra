// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

__global__ void direct(const uint32_t* src, uint32_t* dst, int n) {
    const int x = blockIdx.x * 32 + threadIdx.x;
    const int y = blockIdx.y * 8 + threadIdx.y;
    if (x < n && y < n) dst[x * n + y] = src[y * n + x];
}

template<int Tile, int Pad>
__global__ void tiled(const uint32_t* src, uint32_t* dst, int n) {
    __shared__ uint32_t tile[Tile][Tile + Pad];
    const int x = blockIdx.x * Tile + threadIdx.x;
    const int y = blockIdx.y * Tile + threadIdx.y;
    for (int j = 0; j < Tile; j += 8)
        if (x < n && y + j < n) tile[threadIdx.y + j][threadIdx.x] = src[(y + j) * n + x];
    __syncthreads();
    const int ox = blockIdx.y * Tile + threadIdx.x;
    const int oy = blockIdx.x * Tile + threadIdx.y;
    for (int j = 0; j < Tile; j += 8)
        if (ox < n && oy + j < n) dst[(oy + j) * n + ox] = tile[threadIdx.x][threadIdx.y + j];
}

static void launch(int kind, int width, const uint32_t* src, uint32_t* dst, int n) {
    const int blocks = (n + width - 1) / width;
    if (kind == 1) direct<<<dim3(blocks, (n + 7) / 8), dim3(32, 8)>>>(src, dst, n);
    else if (width == 16) tiled<16, 1><<<dim3(blocks, blocks), dim3(16, 8)>>>(src, dst, n);
    else if (kind == 2) tiled<32, 0><<<dim3(blocks, blocks), dim3(32, 8)>>>(src, dst, n);
    else tiled<32, 1><<<dim3(blocks, blocks), dim3(32, 8)>>>(src, dst, n);
}

struct Workspace {
    int size = 0;
    uint32_t *src = nullptr, *dst = nullptr;
    std::vector<uint32_t> input, output;
    cudaEvent_t start = nullptr, stop = nullptr;

    void prepare(int n) {
        if (size == n) return;
        if (size) {
            check(cudaFree(src));
            check(cudaFree(dst));
        } else {
            check(cudaEventCreate(&start));
            check(cudaEventCreate(&stop));
        }
        size = n;
        const size_t count = size_t(n) * n, bytes = count * sizeof(uint32_t);
        input.resize(count);
        output.resize(count);
        for (size_t i = 0; i < count; ++i) input[i] = uint32_t(i) * 2654435761u + 17u;
        check(cudaMalloc(&src, bytes));
        check(cudaMalloc(&dst, bytes));
        check(cudaMemcpy(src, input.data(), bytes, cudaMemcpyHostToDevice));
    }

    ~Workspace() {
        if (!size) return;
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(stop));
        check(cudaFree(src));
        check(cudaFree(dst));
    }
};

static int sample(Workspace& ws, int kind, int width, int n) {
    if (n < 1 || n > 4096 ||
        !((kind == 1 && width == 32) || (kind == 2 && width == 32) ||
          (kind == 3 && (width == 32 || width == 16)))) return 2;
    ws.prepare(n);
    const auto src = ws.src, dst = ws.dst;
    const auto start = ws.start, stop = ws.stop;
    const size_t bytes = size_t(n) * n * sizeof(uint32_t);
    check(cudaMemset(dst, 0, bytes));
    for (int i = 0; i < 16; ++i) launch(kind, width, src, dst, n);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaEventRecord(start));
    constexpr int repeats = 128;
    for (int i = 0; i < repeats; ++i) launch(kind, width, src, dst, n);
    check(cudaGetLastError());
    check(cudaEventRecord(stop));
    check(cudaEventSynchronize(stop));
    float ms;
    check(cudaEventElapsedTime(&ms, start, stop));
    check(cudaMemcpy(ws.output.data(), dst, bytes, cudaMemcpyDeviceToHost));
    for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x)
            if (ws.output[x * n + y] != ws.input[y * n + x]) return 3;
    std::printf("{\"status\":\"pass\",\"n\":%d,\"time_us\":%.9f}\n", n, 1000.0 * ms / repeats);
    return 0;
}

int main(int argc, char** argv) {
    Workspace ws;
    if (argc == 2 && std::strcmp(argv[1], "--serve") == 0) {
        check(cudaFree(nullptr));
        std::puts("{\"ready\":true}");
        std::fflush(stdout);
        char line[128];
        while (std::fgets(line, sizeof(line), stdin)) {
            int kind, width, n;
            char extra;
            if (!std::strchr(line, '\n') ||
                std::sscanf(line, "%d %d %d %c", &kind, &width, &n, &extra) != 3) return 2;
            if (const int rc = sample(ws, kind, width, n)) return rc;
            std::fflush(stdout);
        }
        return 0;
    }
    if (argc != 4) return 2;
    return sample(ws, std::atoi(argv[1]), std::atoi(argv[2]), std::atoi(argv[3]));
}
