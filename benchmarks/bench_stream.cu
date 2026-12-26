#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>

// Pure read-only 512 MB GDDR7 streaming bandwidth ceiling microbenchmark.
// Mirrors the read-dominated memory access pattern of single-token LLM GEMV.
// Build: nvcc -O3 -arch=sm_120a bench_stream.cu -o bench_stream
__global__ void k_read_sum(const float4 * __restrict__ src, float * __restrict__ dst, size_t n4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (size_t i = idx; i < n4; i += stride) {
        float4 v = src[i];
        acc += v.x + v.y + v.z + v.w;
    }
    if (acc == 123456789.0f) {
        dst[0] = acc;
    }
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int dev = 0;
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);

    const size_t bytes = 512ULL * 1024 * 1024; // 512 MB (>10x L2 on RTX 5070 Ti 48 MB L2)
    float4 * d_src = nullptr;
    float  * d_dst = nullptr;
    cudaMalloc(&d_src, bytes);
    cudaMalloc(&d_dst, 64);
    cudaMemset(d_src, 1, bytes);

    const size_t n4 = bytes / sizeof(float4);
    const int grid = prop.multiProcessorCount * 8;
    for (int i = 0; i < 5; ++i) {
        k_read_sum<<<grid, 256>>>(d_src, d_dst, n4);
    }
    cudaDeviceSynchronize();

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    const int ITERS = 40;
    cudaEventRecord(e0);
    for (int i = 0; i < ITERS; ++i) {
        k_read_sum<<<grid, 256>>>(d_src, d_dst, n4);
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    const double gbs = (bytes / 1e9) / ((ms / ITERS) / 1e3);
    printf("%s (%d SMs): 512 MB read-only ceiling = %.2f ms/iter => %.1f GB/s\n",
           prop.name, prop.multiProcessorCount, ms / ITERS, gbs);

    cudaFree(d_src);
    cudaFree(d_dst);
    return 0;
}
