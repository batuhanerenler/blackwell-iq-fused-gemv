#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>
#include <random>

#define GGML_COMMON_IMPL_CUDA
#define GGML_COMMON_DECL_CUDA
#include "ggml-common.h"

static __device__ __forceinline__ int dp4a_s(int a, int b, int c) { return __dp4a(a, b, c); }
static __device__ __forceinline__ int get_int_b2(const void * x, const int i32) {
    const uint16_t * x16 = (const uint16_t *) x;
    return (int)x16[2*i32 + 0] | ((int)x16[2*i32 + 1] << 16);
}
static __device__ __forceinline__ int get_int_b4(const void * x, const int i32) { return ((const int *) x)[i32]; }
static __device__ __forceinline__ uint32_t unpack_ksigns(const uint8_t v) {
    const uint32_t p = __popc(v) & 1;
    return (uint32_t)(v ^ (p << 7)) * 0x01010101u;
}
static __device__ __forceinline__ uint32_t unpack_ksigns_raw8(const uint8_t v) {
    const uint32_t p = __popc(v) & 1;
    return (uint32_t)(v ^ (p << 7));
}
static __device__ __forceinline__ int fast_apply_signs4(uint32_t grid, uint32_t s4) {
    const uint32_t ones = (s4 * 0x00204081u) & 0x01010101u;
    return (int)((grid ^ (ones * 0xFFu)) + ones);
}
static __device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

static __device__ __forceinline__ float ref_iq3_xxs(const block_iq3_xxs * __restrict__ bq3, const block_q8_1 * __restrict__ bq8_1, int iqs) {
    const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t * q3 = (const uint8_t *) &q3_packed;
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K/16 + iqs/2);
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(iq3xxs_grid[q3[l0 + 0]], iq3xxs_grid[q3[l0 + 1]]);
        const uint32_t signs = unpack_ksigns(aux32 >> (7*l0/2));
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);
        sumi = dp4a_s(grid_l, u0, sumi);
        sumi = dp4a_s(grid_h, u1, sumi);
    }
    const int ls = aux32 >> 28;
    sumi = (ls*sumi + sumi/2)/2;
    return __half2float(bq3->d) * __low2float(bq8_1[iqs/2].ds) * sumi;
}

static __device__ __forceinline__ float opt_iq3_xxs(const block_iq3_xxs * __restrict__ bq3, const block_q8_1 * __restrict__ bq8_1, int iqs, const uint32_t * __restrict__ s_grid) {
    const uintptr_t addr_qs = (uintptr_t)(bq3->qs + 4 * iqs);
    const int mis = (int)(addr_qs & 2);
    const uint32_t * p32 = (const uint32_t *)(addr_qs - mis);
    uint32_t q0, q1;
    if (mis == 0) { q0 = p32[0]; q1 = p32[1]; }
    else { const uint32_t a = p32[0], b = p32[1], c = p32[2]; q0 = __funnelshift_r(a, b, 16); q1 = __funnelshift_r(b, c, 16); }
    const uint32_t aux32 = (uint32_t)get_int_b2(bq3->qs, QK_K/16 + iqs/2);
    const int * uq = (const int *)bq8_1[iqs/2].qs;
    int sumi = 0;
    { const uint32_t s8 = unpack_ksigns_raw8((uint8_t)(aux32 >> 0));  sumi = dp4a_s(fast_apply_signs4(s_grid[(q0>> 0)&0xFF], s8&0xF), uq[0], sumi); sumi = dp4a_s(fast_apply_signs4(s_grid[(q0>> 8)&0xFF], s8>>4), uq[1], sumi); }
    { const uint32_t s8 = unpack_ksigns_raw8((uint8_t)(aux32 >> 7));  sumi = dp4a_s(fast_apply_signs4(s_grid[(q0>>16)&0xFF], s8&0xF), uq[2], sumi); sumi = dp4a_s(fast_apply_signs4(s_grid[(q0>>24)&0xFF], s8>>4), uq[3], sumi); }
    { const uint32_t s8 = unpack_ksigns_raw8((uint8_t)(aux32 >> 14)); sumi = dp4a_s(fast_apply_signs4(s_grid[(q1>> 0)&0xFF], s8&0xF), uq[4], sumi); sumi = dp4a_s(fast_apply_signs4(s_grid[(q1>> 8)&0xFF], s8>>4), uq[5], sumi); }
    { const uint32_t s8 = unpack_ksigns_raw8((uint8_t)(aux32 >> 21)); sumi = dp4a_s(fast_apply_signs4(s_grid[(q1>>16)&0xFF], s8&0xF), uq[6], sumi); sumi = dp4a_s(fast_apply_signs4(s_grid[(q1>>24)&0xFF], s8>>4), uq[7], sumi); }
    const int ls = aux32 >> 28;
    sumi = (ls*sumi + sumi/2)/2;
    return __half2float(bq3->d) * __low2float(bq8_1[iqs/2].ds) * sumi;
}

static __device__ __forceinline__ float ref_iq3_s(const block_iq3_s * __restrict__ bq3, const block_q8_1 * __restrict__ bq8_1, int iqs) {
    const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t * qs = (const uint8_t *) &qs_packed;
    const int qh = bq3->qh[iqs/2];
    const int signs_packed_32 = get_int_b2(bq3->signs, iqs/2);
    const uint8_t * signs_packed_8 = (const uint8_t *) &signs_packed_32;
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(
            iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
            iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
        const int signs0 = __vcmpne4(((signs_packed_8[l0/2] & 0x03) << 7) | ((signs_packed_8[l0/2] & 0x0C) << 21), 0);
        const int signs1 = __vcmpne4(((signs_packed_8[l0/2] & 0x30) << 3) | ((signs_packed_8[l0/2] & 0xC0) << 17), 0);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
        sumi = dp4a_s(grid_l, get_int_b4(bq8_1[iqs/2].qs, l0 + 0), sumi);
        sumi = dp4a_s(grid_h, get_int_b4(bq8_1[iqs/2].qs, l0 + 1), sumi);
    }
    sumi *= 1 + 2*((bq3->scales[iqs/4] >> ((iqs << 1) & 0x04)) & 0x0F);
    return __half2float(bq3->d) * __low2float(bq8_1[iqs/2].ds) * sumi;
}

static __device__ __forceinline__ float opt_iq3_s(const block_iq3_s * __restrict__ bq3, const block_q8_1 * __restrict__ bq8_1, int iqs, const uint32_t * __restrict__ s_grid) {
    const uintptr_t addr_qs = (uintptr_t)(bq3->qs + 4 * iqs);
    const int mis = (int)(addr_qs & 2);
    const uint32_t * p32 = (const uint32_t *)(addr_qs - mis);
    uint32_t q0, q1;
    if (mis == 0) { q0 = p32[0]; q1 = p32[1]; }
    else { const uint32_t a = p32[0], b = p32[1], c = p32[2]; q0 = __funnelshift_r(a, b, 16); q1 = __funnelshift_r(b, c, 16); }
    const uint32_t qh = bq3->qh[iqs/2];
    const uint32_t sp = (uint32_t)get_int_b2(bq3->signs, iqs/2);
    const int * uq = (const int *)bq8_1[iqs/2].qs;
    int sumi = 0;
    sumi = dp4a_s(fast_apply_signs4(s_grid[((q0>> 0)&0xFF)|((qh<<8)&0x100)], (sp>> 0)&0xF), uq[0], sumi);
    sumi = dp4a_s(fast_apply_signs4(s_grid[((q0>> 8)&0xFF)|((qh<<7)&0x100)], (sp>> 4)&0xF), uq[1], sumi);
    sumi = dp4a_s(fast_apply_signs4(s_grid[((q0>>16)&0xFF)|((qh<<6)&0x100)], (sp>> 8)&0xF), uq[2], sumi);
    sumi = dp4a_s(fast_apply_signs4(s_grid[((q0>>24)&0xFF)|((qh<<5)&0x100)], (sp>>12)&0xF), uq[3], sumi);
    sumi = dp4a_s(fast_apply_signs4(s_grid[((q1>> 0)&0xFF)|((qh<<4)&0x100)], (sp>>16)&0xF), uq[4], sumi);
    sumi = dp4a_s(fast_apply_signs4(s_grid[((q1>> 8)&0xFF)|((qh<<3)&0x100)], (sp>>20)&0xF), uq[5], sumi);
    sumi = dp4a_s(fast_apply_signs4(s_grid[((q1>>16)&0xFF)|((qh<<2)&0x100)], (sp>>24)&0xF), uq[6], sumi);
    sumi = dp4a_s(fast_apply_signs4(s_grid[((q1>>24)&0xFF)|((qh<<1)&0x100)], (sp>>28)&0xF), uq[7], sumi);
    sumi *= 1 + 2*((bq3->scales[iqs/4] >> ((iqs << 1) & 0x04)) & 0x0F);
    return __half2float(bq3->d) * __low2float(bq8_1[iqs/2].ds) * sumi;
}

static __device__ __forceinline__ float ref_iq2_s(const block_iq2_s * __restrict__ bq2, const block_q8_1 * __restrict__ bq8_1, int iqs) {
    const int qs_packed = get_int_b2(bq2->qs, iqs/2);
    const uint8_t * qs = (const uint8_t *) &qs_packed;
    const int qh = bq2->qh[iqs/2];
    const int signs_packed_32 = get_int_b2(bq2->qs, QK_K/32 + iqs/2);
    const uint8_t * signs_packed_8 = (const uint8_t *) &signs_packed_32;
    const int ls0 = bq2->scales[iqs/2] & 0x0F;
    const int ls1 = bq2->scales[iqs/2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int * grid_pos = (const int *)(iq2s_grid + (qs[l0/2] | ((qh << (8-l0)) & 0x300)));
        const int signs0 = __vcmpne4(((signs_packed_8[l0/2] & 0x03) << 7) | ((signs_packed_8[l0/2] & 0x0C) << 21), 0);
        const int signs1 = __vcmpne4(((signs_packed_8[l0/2] & 0x30) << 3) | ((signs_packed_8[l0/2] & 0xC0) << 17), 0);
        const int grid_l = __vsub4(grid_pos[0] ^ signs0, signs0);
        const int grid_h = __vsub4(grid_pos[1] ^ signs1, signs1);
        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);
        if (l0 < 4) { sumi0 = dp4a_s(grid_l, u0, sumi0); sumi0 = dp4a_s(grid_h, u1, sumi0); }
        else        { sumi1 = dp4a_s(grid_l, u0, sumi1); sumi1 = dp4a_s(grid_h, u1, sumi1); }
    }
    const int sumi = (sumi0*ls0 + sumi1*ls1 + (sumi0 + sumi1)/2)/4;
    return __half2float(bq2->d) * __low2float(bq8_1[iqs/2].ds) * sumi;
}

static __device__ __forceinline__ float opt_iq2_s(const block_iq2_s * __restrict__ bq2, const block_q8_1 * __restrict__ bq8_1, int iqs, const uint2 * __restrict__ s_grid) {
    const uint32_t qs = (uint32_t)get_int_b2(bq2->qs, iqs/2);
    const uint32_t qh = bq2->qh[iqs/2];
    const uint32_t sp = (uint32_t)get_int_b2(bq2->qs, QK_K/32 + iqs/2);
    const int sc = bq2->scales[iqs/2];
    const int ls0 = sc & 0x0F, ls1 = sc >> 4;
    const int * uq = (const int *)bq8_1[iqs/2].qs;
    int sumi0 = 0, sumi1 = 0;
    { const uint2 gp = s_grid[((qs>> 0)&0xFF)|((qh<<8)&0x300)]; sumi0 = dp4a_s(fast_apply_signs4(gp.x,(sp>> 0)&0xF), uq[0], sumi0); sumi0 = dp4a_s(fast_apply_signs4(gp.y,(sp>> 4)&0xF), uq[1], sumi0); }
    { const uint2 gp = s_grid[((qs>> 8)&0xFF)|((qh<<6)&0x300)]; sumi0 = dp4a_s(fast_apply_signs4(gp.x,(sp>> 8)&0xF), uq[2], sumi0); sumi0 = dp4a_s(fast_apply_signs4(gp.y,(sp>>12)&0xF), uq[3], sumi0); }
    { const uint2 gp = s_grid[((qs>>16)&0xFF)|((qh<<4)&0x300)]; sumi1 = dp4a_s(fast_apply_signs4(gp.x,(sp>>16)&0xF), uq[4], sumi1); sumi1 = dp4a_s(fast_apply_signs4(gp.y,(sp>>20)&0xF), uq[5], sumi1); }
    { const uint2 gp = s_grid[((qs>>24)&0xFF)|((qh<<2)&0x300)]; sumi1 = dp4a_s(fast_apply_signs4(gp.x,(sp>>24)&0xF), uq[6], sumi1); sumi1 = dp4a_s(fast_apply_signs4(gp.y,(sp>>28)&0xF), uq[7], sumi1); }
    const int sumi = (sumi0*ls0 + sumi1*ls1 + (sumi0 + sumi1)/2)/4;
    return __half2float(bq2->d) * __low2float(bq8_1[iqs/2].ds) * sumi;
}

template <typename BlockT, int QTYPE, int NWARPS, int RPB, int MODE>
__launch_bounds__(NWARPS * 32, 1)
__global__ void k_mmvq_cold(const BlockT * __restrict__ x, const block_q8_1 * __restrict__ y, float * __restrict__ dst, int K_blocks, int nrows) {
    __shared__ uint32_t s_lut32[(MODE == 1 || MODE == 3) ? (QTYPE == 0 ? 256 : (QTYPE == 1 ? 512 : 1)) : 1];
    __shared__ uint2    s_lut64[(MODE == 1 || MODE == 3) ? (QTYPE == 2 ? 1024 : 1) : 1];
    const int tid = threadIdx.y * 32 + threadIdx.x;
    if constexpr (MODE == 1 || MODE == 3) {
        if constexpr (QTYPE == 0) { for (int i = tid; i < 256; i += NWARPS * 32) s_lut32[i] = iq3xxs_grid[i]; }
        else if constexpr (QTYPE == 1) { for (int i = tid; i < 512; i += NWARPS * 32) s_lut32[i] = iq3s_grid[i]; }
        else if constexpr (QTYPE == 2) { const uint2 * g2 = (const uint2 *)iq2s_grid; for (int i = tid; i < 1024; i += NWARPS * 32) s_lut64[i] = g2[i]; }
        __syncthreads();
    }
    if constexpr (MODE == 3 || MODE == 4) {
        const int row0 = (blockIdx.x * NWARPS + threadIdx.y) * RPB;
        if (row0 >= nrows) return;
        const int lane = threadIdx.x;
        const int kqs = 2 * (lane & 7);
        float acc[RPB];
#pragma unroll
        for (int r = 0; r < RPB; ++r) acc[r] = 0.0f;
        for (int kbx = lane >> 3; kbx < K_blocks; kbx += 4) {
            const block_q8_1 * yb = y + kbx * 8;
#pragma unroll
            for (int r = 0; r < RPB; ++r) {
                const int rr = min(row0 + r, nrows - 1);
                const BlockT * xb = x + (size_t)rr * K_blocks + kbx;
                if constexpr (MODE == 3) {
                    if constexpr (QTYPE == 0) acc[r] += opt_iq3_xxs((const block_iq3_xxs *)xb, yb, kqs, s_lut32);
                    if constexpr (QTYPE == 1) acc[r] += opt_iq3_s((const block_iq3_s *)xb, yb, kqs, s_lut32);
                    if constexpr (QTYPE == 2) acc[r] += opt_iq2_s((const block_iq2_s *)xb, yb, kqs, s_lut64);
                } else {
                    if constexpr (QTYPE == 0) acc[r] += opt_iq3_xxs((const block_iq3_xxs *)xb, yb, kqs, iq3xxs_grid);
                    if constexpr (QTYPE == 1) acc[r] += opt_iq3_s((const block_iq3_s *)xb, yb, kqs, iq3s_grid);
                    if constexpr (QTYPE == 2) acc[r] += opt_iq2_s((const block_iq2_s *)xb, yb, kqs, (const uint2 *)iq2s_grid);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RPB; ++r) {
            float v = warp_sum(acc[r]);
            if (lane == 0 && row0 + r < nrows) dst[row0 + r] = v;
        }
        return;
    }
    const int row0 = blockIdx.x * RPB;
    const int blocks_per_iter = NWARPS * 4;
    const int kqs = 2 * (tid & 7);
    float acc[RPB];
#pragma unroll
    for (int r = 0; r < RPB; ++r) acc[r] = 0.0f;
    for (int kbx = tid >> 3; kbx < K_blocks; kbx += blocks_per_iter) {
        const block_q8_1 * yb = y + kbx * 8;
#pragma unroll
        for (int r = 0; r < RPB; ++r) {
            const int rr = min(row0 + r, nrows - 1);
            const BlockT * xb = x + (size_t)rr * K_blocks + kbx;
            if constexpr (MODE == 0) {
                if constexpr (QTYPE == 0) acc[r] += ref_iq3_xxs((const block_iq3_xxs *)xb, yb, kqs);
                if constexpr (QTYPE == 1) acc[r] += ref_iq3_s((const block_iq3_s *)xb, yb, kqs);
                if constexpr (QTYPE == 2) acc[r] += ref_iq2_s((const block_iq2_s *)xb, yb, kqs);
            } else if constexpr (MODE == 1) {
                if constexpr (QTYPE == 0) acc[r] += opt_iq3_xxs((const block_iq3_xxs *)xb, yb, kqs, s_lut32);
                if constexpr (QTYPE == 1) acc[r] += opt_iq3_s((const block_iq3_s *)xb, yb, kqs, s_lut32);
                if constexpr (QTYPE == 2) acc[r] += opt_iq2_s((const block_iq2_s *)xb, yb, kqs, s_lut64);
            } else if constexpr (MODE == 2) {
                if constexpr (QTYPE == 0) acc[r] += opt_iq3_xxs((const block_iq3_xxs *)xb, yb, kqs, iq3xxs_grid);
                if constexpr (QTYPE == 1) acc[r] += opt_iq3_s((const block_iq3_s *)xb, yb, kqs, iq3s_grid);
                if constexpr (QTYPE == 2) acc[r] += opt_iq2_s((const block_iq2_s *)xb, yb, kqs, (const uint2 *)iq2s_grid);
            }
        }
    }
    __shared__ float s_red[NWARPS > 1 ? NWARPS - 1 : 1][RPB][32];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int r = 0; r < RPB; ++r) s_red[threadIdx.y - 1][r][threadIdx.x] = acc[r];
    }
    __syncthreads();
    if (threadIdx.y == 0) {
#pragma unroll
        for (int r = 0; r < RPB; ++r) {
#pragma unroll
            for (int w = 0; w < NWARPS - 1; ++w) acc[r] += s_red[w][r][threadIdx.x];
            float v = warp_sum(acc[r]);
            if (threadIdx.x == 0 && row0 + r < nrows) dst[row0 + r] = v;
        }
    }
}

template <typename BlockT, int QTYPE, int NWARPS, int RPB, int MODE>
void run_cold(const char * label, const std::vector<BlockT *> & ring_x, const block_q8_1 * d_y, float * d_out, int K, int M, double bytes) {
    int K_blocks = K / 256;
    dim3 block(32, NWARPS);
    int grid_x = (MODE == 3 || MODE == 4) ? ((M + NWARPS * RPB - 1) / (NWARPS * RPB)) : ((M + RPB - 1) / RPB);
    dim3 grid(grid_x);
    int R = (int)ring_x.size();
    for (int i = 0; i < R; ++i) k_mmvq_cold<BlockT, QTYPE, NWARPS, RPB, MODE><<<grid, block>>>(ring_x[i], d_y, d_out, K_blocks, M);
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    const int ITERS = 48;
    cudaEventRecord(e0);
    for (int i = 0; i < ITERS; ++i) k_mmvq_cold<BlockT, QTYPE, NWARPS, RPB, MODE><<<grid, block>>>(ring_x[i % R], d_y, d_out, K_blocks, M);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
    double us = (ms * 1000.0) / ITERS;
    double gbs = (bytes / 1e9) / (us / 1e6);
    printf("  %-38s | %7.1f us | %6.1f GB/s (%5.1f%%)\n", label, us, gbs, 100.0 * gbs / 896.0);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
}

template <typename BlockT, int QTYPE>
void bench_cold_type(const char * name, int K, int M) {
    size_t nblocks = (size_t)(K / 256) * M;
    size_t xbytes = nblocks * sizeof(BlockT);
    size_t ybytes = (size_t)(K / 32) * sizeof(block_q8_1);
    int R = std::max(6, (int)(320e6 / xbytes) + 1); // >= 320 MB ring -> 100% COLD GDDR7 (6.5x L2!)
    printf("\n=== COLD-VRAM %s [%dx%d] (%.2f MB x %d = %.0f MB ring) ===\n", name, K, M, xbytes / 1e6, R, xbytes * R / 1e6);

    std::vector<uint8_t> hx(xbytes);
    std::vector<block_q8_1> hy(K / 32);
    std::mt19937 rng(42);
    for (size_t i = 0; i < xbytes; ++i) hx[i] = rng() & 0xFF;
    BlockT * bptr = (BlockT *)hx.data();
    for (size_t i = 0; i < nblocks; ++i) bptr[i].d = __float2half(0.01f);
    for (int i = 0; i < K / 32; ++i) {
        hy[i].ds = __halves2half2(__float2half(0.02f), __float2half(0.0f));
        for (int j = 0; j < 32; ++j) hy[i].qs[j] = (int8_t)((rng() % 120) - 60);
    }

    std::vector<BlockT *> ring_x(R);
    for (int i = 0; i < R; ++i) {
        cudaMalloc(&ring_x[i], xbytes);
        cudaMemcpy(ring_x[i], hx.data(), xbytes, cudaMemcpyHostToDevice);
    }
    block_q8_1 * d_y; float * d_out;
    cudaMalloc(&d_y, ybytes); cudaMalloc(&d_out, M * sizeof(float));
    cudaMemcpy(d_y, hy.data(), ybytes, cudaMemcpyHostToDevice);

    double bytes = (double)(xbytes + ybytes + M * sizeof(float));
    run_cold<BlockT, QTYPE, 4, 1, 0>("REF  llama.cpp (nw=4, rpb=1)",          ring_x, d_y, d_out, K, M, bytes);
    run_cold<BlockT, QTYPE, 4, 1, 2>("OPT-ALU only (nw=4, rpb=1, no-smem)",  ring_x, d_y, d_out, K, M, bytes);
    run_cold<BlockT, QTYPE, 4, 2, 2>("OPT-ALU only (nw=4, rpb=2, no-smem)",  ring_x, d_y, d_out, K, M, bytes);
    run_cold<BlockT, QTYPE, 4, 1, 1>("OPT-ALU+SMEM (nw=4, rpb=1)",           ring_x, d_y, d_out, K, M, bytes);
    run_cold<BlockT, QTYPE, 4, 2, 1>("OPT-ALU+SMEM (nw=4, rpb=2)",           ring_x, d_y, d_out, K, M, bytes);
    run_cold<BlockT, QTYPE, 4, 1, 4>("OPT-1W/row no-smem (nw=4, rpb=1/w)",   ring_x, d_y, d_out, K, M, bytes);
    run_cold<BlockT, QTYPE, 4, 2, 4>("OPT-1W/row no-smem (nw=4, rpb=2/w)",   ring_x, d_y, d_out, K, M, bytes);
    run_cold<BlockT, QTYPE, 4, 2, 3>("OPT-1W/row SMEM    (nw=4, rpb=2/w)",   ring_x, d_y, d_out, K, M, bytes);
    run_cold<BlockT, QTYPE, 8, 2, 3>("OPT-1W/row SMEM    (nw=8, rpb=2/w)",   ring_x, d_y, d_out, K, M, bytes);

    for (auto p : ring_x) cudaFree(p);
    cudaFree(d_y); cudaFree(d_out);
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    bench_cold_type<block_iq3_xxs, 0>("IQ3_XXS", 6656, 19968);
    bench_cold_type<block_iq3_xxs, 0>("IQ3_XXS", 19968, 6656);
    bench_cold_type<block_iq3_s,   1>("IQ3_S",   6656, 19968);
    bench_cold_type<block_iq3_s,   1>("IQ3_S",   19968, 6656);
    bench_cold_type<block_iq2_s,   2>("IQ2_S",   6656, 19968);
    bench_cold_type<block_iq2_s,   2>("IQ2_S",   19968, 6656);
    return 0;
}
