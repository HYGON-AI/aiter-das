// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "moe_shared_expert_gated.h"
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <c10/hip/HIPException.h>
#include <cstdint>
#include <cmath>

namespace aiter {
namespace moe {

using v4bh = __bf16 __attribute__((ext_vector_type(4)));
using v4f  = float  __attribute__((ext_vector_type(4)));

struct __align__(16) bf16x8 {
    uint16_t v[8];
};

__device__ __forceinline__ float bf16_bits_to_float(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t float_to_bf16_bits_rne(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_silu(float x) {
    return x * fast_sigmoid(x);
}

__device__ __forceinline__ float wave64_reduce_sum(float val) {
    val += __shfl_down(val, 32, 64);
    val += __shfl_down(val, 16, 64);
    val += __shfl_down(val, 8, 64);
    val += __shfl_down(val, 4, 64);
    val += __shfl_down(val, 2, 64);
    val += __shfl_down(val, 1, 64);
    return val;
}

template <int WIDTH>
__device__ __forceinline__ float subwave_reduce_sum(float val) {
    if constexpr (WIDTH >= 64) val += __shfl_down(val, 32, WIDTH);
    if constexpr (WIDTH >= 32) val += __shfl_down(val, 16, WIDTH);
    if constexpr (WIDTH >= 16) val += __shfl_down(val, 8, WIDTH);
    if constexpr (WIDTH >= 8)  val += __shfl_down(val, 4, WIDTH);
    if constexpr (WIDTH >= 4)  val += __shfl_down(val, 2, WIDTH);
    if constexpr (WIDTH >= 2)  val += __shfl_down(val, 1, WIDTH);
    return val;
}

__device__ __forceinline__ v4f hcu_mmac_16x16x16_bf16(v4bh a, v4bh b, v4f c) {
#if defined(__gfx936__) || defined(__gfx928__)
    return __builtin_amdgcn_mmac_f32_16x16x16bf16(a, b, c);
#elif defined(__gfx938__) || defined(__gfx946__)
    return __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(a, b, c, false, false);
#else
    return c;
#endif
}

// ============================================================================
// PATH 1 (T <= 2): Single-Launch 128-bit Vectorized GEMV (GPU-side d_gen Graph-safe!)
// ============================================================================
template <int H, int I, int BM>
__launch_bounds__(256, 2)
__global__ void fused_shared_expert_single_launch_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_gate_up_bf16,
    const uint16_t* __restrict__ w_down_bf16,
    const uint16_t* __restrict__ w_egate_bf16,
    uint16_t* __restrict__ out_bf16,
    float* __restrict__ ws_h,
    float* __restrict__ ws_g,
    int32_t* __restrict__ ws_barrier,
    int32_t* __restrict__ ws_d_gen,
    int T,
    int P) {
    static_assert(H == 2048, "Specialized for Qwen4 H=2048");
    static_assert(I == 128 || I == 256 || I == 512, "I must be 128, 256, or 512");
    constexpr int VECS_PER_LANE = H / 512;
    constexpr int NUM_WAVES = 4;

    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane = tid & 63;
    const int p_id = blockIdx.x;
    const int t_block = blockIdx.y;
    const int t_base = t_block * BM;

    // Graph-safe GPU-side barrier target read BEFORE barrier (stores cumulative CTA arrivals,
    // so alternating P=32 (T=1, I=128) and NUM_CTAS=64 (T=2..32) on the same workspace never deadlocks).
    int target = 0;
    if (tid == 0) {
        target = __scoped_atomic_load_n(&ws_d_gen[t_block], __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + P;
    }

    bf16x8 x_reg[BM][VECS_PER_LANE];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        int t = t_base + m;
        if (t < T) {
            const bf16x8* x_row = reinterpret_cast<const bf16x8*>(x_bf16 + static_cast<size_t>(t) * H);
            #pragma unroll
            for (int v = 0; v < VECS_PER_LANE; ++v) x_reg[m][v] = x_row[v * 64 + lane];
        }
    }

    if (p_id == 0 && wave_id == 0) {
        if (w_egate_bf16 != nullptr) {
            const bf16x8* weg_row = reinterpret_cast<const bf16x8*>(w_egate_bf16);
            float g_acc[BM];
            #pragma unroll
            for (int m = 0; m < BM; ++m) g_acc[m] = 0.0f;
            #pragma unroll
            for (int v = 0; v < VECS_PER_LANE; ++v) {
                bf16x8 wv = weg_row[v * 64 + lane];
                float wf[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) wf[j] = bf16_bits_to_float(wv.v[j]);
                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                    float s0 = bf16_bits_to_float(x_reg[m][v].v[0]) * wf[0] + bf16_bits_to_float(x_reg[m][v].v[4]) * wf[4];
                    float s1 = bf16_bits_to_float(x_reg[m][v].v[1]) * wf[1] + bf16_bits_to_float(x_reg[m][v].v[5]) * wf[5];
                    float s2 = bf16_bits_to_float(x_reg[m][v].v[2]) * wf[2] + bf16_bits_to_float(x_reg[m][v].v[6]) * wf[6];
                    float s3 = bf16_bits_to_float(x_reg[m][v].v[3]) * wf[3] + bf16_bits_to_float(x_reg[m][v].v[7]) * wf[7];
                    g_acc[m] += (s0 + s1) + (s2 + s3);
                }
            }
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                float gv = wave64_reduce_sum(g_acc[m]);
                if (lane == 0 && (t_base + m) < T) {
                    *reinterpret_cast<volatile float*>(&ws_g[t_base + m]) = fast_sigmoid(gv);
                }
            }
        } else if (lane == 0) {
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if ((t_base + m) < T) *reinterpret_cast<volatile float*>(&ws_g[t_base + m]) = 1.0f;
            }
        }
    }

    const int i_per_blk = (I + P - 1) / P;
    const int i_start = p_id * i_per_blk;
    const int i_end = (i_start + i_per_blk < I) ? (i_start + i_per_blk) : I;

    for (int idx = i_start + wave_id; idx < i_end; idx += NUM_WAVES) {
        const bf16x8* wg_row = reinterpret_cast<const bf16x8*>(w_gate_up_bf16 + static_cast<size_t>(idx) * H);
        const bf16x8* wu_row = reinterpret_cast<const bf16x8*>(w_gate_up_bf16 + static_cast<size_t>(I + idx) * H);
        float acc_g[BM], acc_u[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

        #pragma unroll
        for (int v = 0; v < VECS_PER_LANE; ++v) {
            bf16x8 wgv = wg_row[v * 64 + lane];
            bf16x8 wuv = wu_row[v * 64 + lane];
            float wgf[8], wuf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                wgf[j] = bf16_bits_to_float(wgv.v[j]);
                wuf[j] = bf16_bits_to_float(wuv.v[j]);
            }
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                float xf[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) xf[j] = bf16_bits_to_float(x_reg[m][v].v[j]);
                float sg0 = xf[0] * wgf[0] + xf[4] * wgf[4];
                float sg1 = xf[1] * wgf[1] + xf[5] * wgf[5];
                float sg2 = xf[2] * wgf[2] + xf[6] * wgf[6];
                float sg3 = xf[3] * wgf[3] + xf[7] * wgf[7];
                acc_g[m] += (sg0 + sg1) + (sg2 + sg3);
                float su0 = xf[0] * wuf[0] + xf[4] * wuf[4];
                float su1 = xf[1] * wuf[1] + xf[5] * wuf[5];
                float su2 = xf[2] * wuf[2] + xf[6] * wuf[6];
                float su3 = xf[3] * wuf[3] + xf[7] * wuf[7];
                acc_u[m] += (su0 + su1) + (su2 + su3);
            }
        }
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float gv = wave64_reduce_sum(acc_g[m]);
            float uv = wave64_reduce_sum(acc_u[m]);
            if (lane == 0 && (t_base + m) < T) {
                *reinterpret_cast<volatile float*>(ws_h + static_cast<size_t>(t_base + m) * I + idx) = fast_silu(gv) * uv;
            }
        }
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence();
        __scoped_atomic_fetch_add(&ws_barrier[t_block], 1, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        while (static_cast<int>(__scoped_atomic_load_n(&ws_barrier[t_block], __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) - target) < 0) {}
        __threadfence();
        if (p_id == 0) __scoped_atomic_store_n(&ws_d_gen[t_block], target, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();

    constexpr int GROUP_W = I / 8;
    constexpr int GROUPS_PER_WAVE = 64 / GROUP_W;
    constexpr int GROUPS_PER_BLK = NUM_WAVES * GROUPS_PER_WAVE;
    const int sub_id = lane / GROUP_W;
    const int sub_lane = lane % GROUP_W;
    const int global_group_in_blk = wave_id * GROUPS_PER_WAVE + sub_id;

    float h_reg[BM][8];
    float g_scalar[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        int t = t_base + m;
        if (t < T) {
            g_scalar[m] = *reinterpret_cast<const volatile float*>(&ws_g[t]);
            const volatile float* h_ptr = ws_h + static_cast<size_t>(t) * I + sub_lane * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) h_reg[m][j] = h_ptr[j];
        } else {
            g_scalar[m] = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) h_reg[m][j] = 0.0f;
        }
    }

    const int h_per_blk = (H + P - 1) / P;
    const int h_start = p_id * h_per_blk;
    const int h_end = (h_start + h_per_blk < H) ? (h_start + h_per_blk) : H;

    for (int hr = h_start + global_group_in_blk; hr < h_end; hr += GROUPS_PER_BLK) {
        const bf16x8* wd_row = reinterpret_cast<const bf16x8*>(w_down_bf16 + static_cast<size_t>(hr) * I);
        bf16x8 wdv = wd_row[sub_lane];
        float wdf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) wdf[j] = bf16_bits_to_float(wdv.v[j]);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float s0 = h_reg[m][0] * wdf[0] + h_reg[m][4] * wdf[4];
            float s1 = h_reg[m][1] * wdf[1] + h_reg[m][5] * wdf[5];
            float s2 = h_reg[m][2] * wdf[2] + h_reg[m][6] * wdf[6];
            float s3 = h_reg[m][3] * wdf[3] + h_reg[m][7] * wdf[7];
            float sum = subwave_reduce_sum<GROUP_W>((s0 + s1) + (s2 + s3));
            if (sub_lane == 0 && (t_base + m) < T) {
                out_bf16[static_cast<size_t>(t_base + m) * H + hr] = float_to_bf16_bits_rne(sum * g_scalar[m]);
            }
        }
    }
}

// ============================================================================
// PATH 2 (MTP1/MTP3 & GPU Graph Sweet Spot: T = 3..32):
//   SINGLE-LAUNCH 64-CTA PERSISTENT SPLIT-K MMAC KERNEL!
//   Fixes the Graph-mode T=4/16/32 gap vs AITER:
//     - Eliminates the 2nd kernel launch AND saturates 64/80 CUs in BOTH phases!
//     - Phase 1: 64 CTAs = (I/16) i_tiles x T_BLKS x P_K split-K (4..8 iters/wave!)
//       Last CTA of each (t_block, i_tile) reduces P_K partials -> L2 ws_h_bf16[T, I]
//     - ONE GPU-side d_gen barrier across 64 CTAs (~0.8 us in L2, 100% Graph-safe!)
//     - Phase 2: ALL 64 CTAs immediately run down_proj * ws_g -> out[T, H]:
//       * T_BLKS=1 (T=3..16): 64 CTAs x 32 H-rows/CTA (2 waves/16 rows split-K over I!)
//       * T_BLKS=2 (T=17..32): 32 H-tiles x 2 t_blocks = 64 CTAs (4 waves x 16 rows)
// ============================================================================
template <int H, int I, int P_K, int T_BLKS>
__launch_bounds__(256, 2)
__global__ void fused_shared_expert_persistent_mmac_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_gate_up_bf16,
    const uint16_t* __restrict__ w_down_bf16,
    const uint16_t* __restrict__ w_egate_bf16,
    uint16_t* __restrict__ out_bf16,
    float2* __restrict__ ws_gu,
    uint16_t* __restrict__ ws_h_bf16,
    float* __restrict__ ws_g,
    int32_t* __restrict__ ws_tile_cnt,
    int32_t* __restrict__ ws_barrier,
    int32_t* __restrict__ ws_d_gen,
    int T) {
    constexpr int NUM_WAVES = 4;
    constexpr int I_TILES = I / 16;
    constexpr int NUM_CTAS = 64;
    static_assert(I_TILES * T_BLKS * P_K == NUM_CTAS, "Grid must be exact 64 CTAs (< 80 CUs)");
    constexpr int K_PER_CTA = H / P_K;
    constexpr int K_PER_WAVE = K_PER_CTA / NUM_WAVES;

    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane = tid & 63;
    const int bid = blockIdx.x;  // 0..63

    int target = 0;
    if (tid == 0) {
        target = __scoped_atomic_load_n(&ws_d_gen[0], __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + NUM_CTAS;
    }

    const int k_tile = bid % P_K;
    const int tile_linear = bid / P_K;       // 0 .. I_TILES * T_BLKS - 1
    const int i_tile = tile_linear % I_TILES;
    const int t_block = tile_linear / I_TILES;
    const int i_base = i_tile * 16;
    const int t_base = t_block * 16;

    __shared__ uint16_t smem_a[NUM_WAVES][16][36];
    __shared__ uint16_t smem_bg[NUM_WAVES][16][36];
    __shared__ uint16_t smem_bu[NUM_WAVES][16][36];
    __shared__ float smem_cg[NUM_WAVES][16][16];
    __shared__ float smem_cu[NUM_WAVES][16][16];

    // Expert gate sigmoid computed in parallel by (i_tile==0 && k_tile==0) for each t_block
    if (i_tile == 0 && k_tile == 0) {
        if (w_egate_bf16 != nullptr) {
            constexpr int VECS = H / 512;
            const bf16x8* weg = reinterpret_cast<const bf16x8*>(w_egate_bf16);
            bf16x8 wv[VECS];
            #pragma unroll
            for (int v = 0; v < VECS; ++v) wv[v] = weg[v * 64 + lane];
            for (int m = wave_id; m < 16; m += NUM_WAVES) {
                int t = t_base + m;
                if (t < T) {
                    const bf16x8* xr = reinterpret_cast<const bf16x8*>(x_bf16 + static_cast<size_t>(t) * H);
                    float acc = 0.0f;
                    #pragma unroll
                    for (int v = 0; v < VECS; ++v) {
                        bf16x8 xv = xr[v * 64 + lane];
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            acc += bf16_bits_to_float(xv.v[j]) * bf16_bits_to_float(wv[v].v[j]);
                        }
                    }
                    float gv = wave64_reduce_sum(acc);
                    if (lane == 0) *reinterpret_cast<volatile float*>(&ws_g[t]) = fast_sigmoid(gv);
                }
            }
        } else if (tid < 16 && (t_base + tid) < T) {
            *reinterpret_cast<volatile float*>(&ws_g[t_base + tid]) = 1.0f;
        }
    }

    const int load_r = lane >> 2;
    const int load_c8 = (lane & 3) * 8;
    const int mma_r = lane & 15;
    const int mma_g = lane >> 4;
    const int k_begin = k_tile * K_PER_CTA + wave_id * K_PER_WAVE;
    const int k_end = k_begin + K_PER_WAVE;
    const bool valid_m = (t_base + load_r) < T;

    v4f acc_g = {0.0f, 0.0f, 0.0f, 0.0f};
    v4f acc_u = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k = k_begin; k < k_end; k += 32) {
        bf16x8 av = {{0, 0, 0, 0, 0, 0, 0, 0}};
        if (valid_m) {
            av = *reinterpret_cast<const bf16x8*>(
                x_bf16 + static_cast<size_t>(t_base + load_r) * H + k + load_c8);
        }
        bf16x8 bgv = *reinterpret_cast<const bf16x8*>(
            w_gate_up_bf16 + static_cast<size_t>(i_base + load_r) * H + k + load_c8);
        bf16x8 buv = *reinterpret_cast<const bf16x8*>(
            w_gate_up_bf16 + static_cast<size_t>(I + i_base + load_r) * H + k + load_c8);

        *reinterpret_cast<bf16x8*>(&smem_a[wave_id][load_r][load_c8]) = av;
        *reinterpret_cast<bf16x8*>(&smem_bg[wave_id][load_r][load_c8]) = bgv;
        *reinterpret_cast<bf16x8*>(&smem_bu[wave_id][load_r][load_c8]) = buv;
        asm volatile("" ::: "memory");

        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            v4bh fa = *reinterpret_cast<const v4bh*>(&smem_a[wave_id][mma_r][kk + mma_g * 4]);
            v4bh fbg = *reinterpret_cast<const v4bh*>(&smem_bg[wave_id][mma_r][kk + mma_g * 4]);
            v4bh fbu = *reinterpret_cast<const v4bh*>(&smem_bu[wave_id][mma_r][kk + mma_g * 4]);
            acc_g = hcu_mmac_16x16x16_bf16(fa, fbg, acc_g);
            acc_u = hcu_mmac_16x16x16_bf16(fa, fbu, acc_u);
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int col = i * 4 + mma_g;
        smem_cg[wave_id][mma_r][col] = acc_g[i];
        smem_cu[wave_id][mma_r][col] = acc_u[i];
    }
    __syncthreads();

    const int m_out = tid >> 4;
    const int n_out = tid & 15;
    const int t_out = t_base + m_out;

    if constexpr (P_K == 1) {
        if (t_out < T) {
            float gv = smem_cg[0][m_out][n_out] + smem_cg[1][m_out][n_out]
                     + smem_cg[2][m_out][n_out] + smem_cg[3][m_out][n_out];
            float uv = smem_cu[0][m_out][n_out] + smem_cu[1][m_out][n_out]
                     + smem_cu[2][m_out][n_out] + smem_cu[3][m_out][n_out];
            *reinterpret_cast<volatile uint16_t*>(ws_h_bf16 + static_cast<size_t>(t_out) * I + i_base + n_out) =
                float_to_bf16_bits_rne(fast_silu(gv) * uv);
        }
    } else {
        const size_t plane = static_cast<size_t>(T) * I;
        if (t_out < T) {
            float gv = smem_cg[0][m_out][n_out] + smem_cg[1][m_out][n_out]
                     + smem_cg[2][m_out][n_out] + smem_cg[3][m_out][n_out];
            float uv = smem_cu[0][m_out][n_out] + smem_cu[1][m_out][n_out]
                     + smem_cu[2][m_out][n_out] + smem_cu[3][m_out][n_out];
            float2* dst = ws_gu + static_cast<size_t>(k_tile) * plane + static_cast<size_t>(t_out) * I + i_base + n_out;
            *reinterpret_cast<volatile float*>(&dst->x) = gv;
            *reinterpret_cast<volatile float*>(&dst->y) = uv;
        }
        __syncthreads();
        __shared__ int is_last_k;
        if (tid == 0) {
            __threadfence();
            int prev = __scoped_atomic_fetch_add(&ws_tile_cnt[tile_linear], 1, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
            is_last_k = (prev == P_K - 1) ? 1 : 0;
        }
        __syncthreads();
        if (is_last_k) {
            __threadfence();
            if (t_out < T) {
                float gv = 0.0f, uv = 0.0f;
                #pragma unroll
                for (int kp = 0; kp < P_K; ++kp) {
                    const float2* src = ws_gu + static_cast<size_t>(kp) * plane + static_cast<size_t>(t_out) * I + i_base + n_out;
                    gv += *reinterpret_cast<const volatile float*>(&src->x);
                    uv += *reinterpret_cast<const volatile float*>(&src->y);
                }
                *reinterpret_cast<volatile uint16_t*>(ws_h_bf16 + static_cast<size_t>(t_out) * I + i_base + n_out) =
                    float_to_bf16_bits_rne(fast_silu(gv) * uv);
            }
            __syncthreads();
            if (tid == 0) {
                __scoped_atomic_store_n(&ws_tile_cnt[tile_linear], 0, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
        }
    }

    // ONE SINGLE GPU-side cumulative L2 barrier across all 64 CTAs!
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        __scoped_atomic_fetch_add(&ws_barrier[0], 1, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        while (static_cast<int>(__scoped_atomic_load_n(&ws_barrier[0], __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) - target) < 0) {}
        __threadfence();
        if (bid == 0) __scoped_atomic_store_n(&ws_d_gen[0], target, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();

    // ========================================================================
    // PHASE 2 (ALL 64 CTAs immediately run down_proj * ws_g -> out[T, H])!
    // ========================================================================
    if constexpr (T_BLKS == 1) {
        // 64 CTAs cover H=2048 -> 32 output rows/CTA!
        // Wave 0 & 1 split I in half for rows [0..15]; Wave 2 & 3 split I in half for rows [16..31]!
        // ZERO __syncthreads() in K-loop!
        const int h_cta = bid * 32;
        const int row_group = wave_id >> 1;      // 0 or 1
        const int k_half = wave_id & 1;          // 0 or 1
        const int h_wave = h_cta + row_group * 16;
        constexpr int I_HALF = I / 2;
        const int k2_begin = k_half * I_HALF;
        const int k2_end = k2_begin + I_HALF;
        const bool valid_m2 = load_r < T;

        v4f acc2 = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = k2_begin; k < k2_end; k += 32) {
            bf16x8 av = {{0, 0, 0, 0, 0, 0, 0, 0}};
            if (valid_m2) {
                av = *reinterpret_cast<const bf16x8*>(
                    ws_h_bf16 + static_cast<size_t>(load_r) * I + k + load_c8);
            }
            bf16x8 bv = *reinterpret_cast<const bf16x8*>(
                w_down_bf16 + static_cast<size_t>(h_wave + load_r) * I + k + load_c8);
            *reinterpret_cast<bf16x8*>(&smem_a[wave_id][load_r][load_c8]) = av;
            *reinterpret_cast<bf16x8*>(&smem_bg[wave_id][load_r][load_c8]) = bv;
            asm volatile("" ::: "memory");

            #pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                v4bh fa = *reinterpret_cast<const v4bh*>(&smem_a[wave_id][mma_r][kk + mma_g * 4]);
                v4bh fb = *reinterpret_cast<const v4bh*>(&smem_bg[wave_id][mma_r][kk + mma_g * 4]);
                acc2 = hcu_mmac_16x16x16_bf16(fa, fb, acc2);
            }
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            smem_cg[wave_id][mma_r][i * 4 + mma_g] = acc2[i];
        }
        __syncthreads();

        // Write 16 tokens x 32 H-rows using 256 threads (2 cols per thread!)
        const int m2 = tid >> 4;
        const int n2 = tid & 15;
        if (m2 < T) {
            float g_s = *reinterpret_cast<const volatile float*>(&ws_g[m2]);
            float v0 = smem_cg[0][m2][n2] + smem_cg[1][m2][n2];
            float v1 = smem_cg[2][m2][n2] + smem_cg[3][m2][n2];
            out_bf16[static_cast<size_t>(m2) * H + h_cta + n2]      = float_to_bf16_bits_rne(v0 * g_s);
            out_bf16[static_cast<size_t>(m2) * H + h_cta + 16 + n2] = float_to_bf16_bits_rne(v1 * g_s);
        }
    } else {
        // T_BLKS == 2: 64 CTAs = 32 H-tiles (64 rows/CTA) x 2 t_blocks!
        const int h_tile = bid & 31;
        const int tb2 = bid >> 5;
        const int t2_base = tb2 * 16;
        const int h_base = h_tile * 64 + wave_id * 16;
        const bool valid_m2 = (t2_base + load_r) < T;

        v4f acc2 = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = 0; k < I; k += 32) {
            if (wave_id == 0) {
                bf16x8 av = {{0, 0, 0, 0, 0, 0, 0, 0}};
                if (valid_m2) {
                    av = *reinterpret_cast<const bf16x8*>(
                        ws_h_bf16 + static_cast<size_t>(t2_base + load_r) * I + k + load_c8);
                }
                *reinterpret_cast<bf16x8*>(&smem_a[0][load_r][load_c8]) = av;
            }
            bf16x8 bv = *reinterpret_cast<const bf16x8*>(
                w_down_bf16 + static_cast<size_t>(h_base + load_r) * I + k + load_c8);
            *reinterpret_cast<bf16x8*>(&smem_bg[wave_id][load_r][load_c8]) = bv;
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                v4bh fa = *reinterpret_cast<const v4bh*>(&smem_a[0][mma_r][kk + mma_g * 4]);
                v4bh fb = *reinterpret_cast<const v4bh*>(&smem_bg[wave_id][mma_r][kk + mma_g * 4]);
                acc2 = hcu_mmac_16x16x16_bf16(fa, fb, acc2);
            }
            __syncthreads();
        }

        const int t2 = t2_base + mma_r;
        if (t2 < T) {
            float g_s = *reinterpret_cast<const volatile float*>(&ws_g[t2]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                out_bf16[static_cast<size_t>(t2) * H + h_base + i * 4 + mma_g] =
                    float_to_bf16_bits_rne(acc2[i] * g_s);
            }
        }
    }
}

// ============================================================================
// PATH 3 (Large Batch / Piecewise Prefill: T > 32): 2-Kernel High-Occupancy MMAC
// ============================================================================
template <int H, int I>
__launch_bounds__(256, 4)
__global__ void fused_shared_expert_stage1_mmac_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_gate_up_bf16,
    const uint16_t* __restrict__ w_egate_bf16,
    uint16_t* __restrict__ ws_h_bf16,
    float* __restrict__ ws_g,
    int T) {
    constexpr int NUM_WAVES = 4;
    constexpr int K_PER_WAVE = H / NUM_WAVES;

    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane = tid & 63;
    const int i_tile = blockIdx.x;
    const int t_block = blockIdx.y;
    const int i_base = i_tile * 16;
    const int t_base = t_block * 16;

    __shared__ uint16_t smem_a[NUM_WAVES][16][36];
    __shared__ uint16_t smem_bg[NUM_WAVES][16][36];
    __shared__ uint16_t smem_bu[NUM_WAVES][16][36];
    __shared__ float smem_cg[NUM_WAVES][16][16];
    __shared__ float smem_cu[NUM_WAVES][16][16];

    if (i_tile == 0) {
        if (w_egate_bf16 != nullptr) {
            constexpr int VECS = H / 512;
            const bf16x8* weg = reinterpret_cast<const bf16x8*>(w_egate_bf16);
            bf16x8 wv[VECS];
            #pragma unroll
            for (int v = 0; v < VECS; ++v) wv[v] = weg[v * 64 + lane];
            for (int m = wave_id; m < 16; m += NUM_WAVES) {
                int t = t_base + m;
                if (t < T) {
                    const bf16x8* xr = reinterpret_cast<const bf16x8*>(x_bf16 + static_cast<size_t>(t) * H);
                    float acc = 0.0f;
                    #pragma unroll
                    for (int v = 0; v < VECS; ++v) {
                        bf16x8 xv = xr[v * 64 + lane];
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            acc += bf16_bits_to_float(xv.v[j]) * bf16_bits_to_float(wv[v].v[j]);
                        }
                    }
                    float gv = wave64_reduce_sum(acc);
                    if (lane == 0) ws_g[t] = fast_sigmoid(gv);
                }
            }
        } else if (tid < 16 && (t_base + tid) < T) {
            ws_g[t_base + tid] = 1.0f;
        }
    }

    const int load_r = lane >> 2;
    const int load_c8 = (lane & 3) * 8;
    const int mma_r = lane & 15;
    const int mma_g = lane >> 4;
    const int k_begin = wave_id * K_PER_WAVE;
    const int k_end = k_begin + K_PER_WAVE;
    const bool valid_m = (t_base + load_r) < T;

    v4f acc_g = {0.0f, 0.0f, 0.0f, 0.0f};
    v4f acc_u = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k = k_begin; k < k_end; k += 32) {
        bf16x8 av = {{0, 0, 0, 0, 0, 0, 0, 0}};
        if (valid_m) {
            av = *reinterpret_cast<const bf16x8*>(
                x_bf16 + static_cast<size_t>(t_base + load_r) * H + k + load_c8);
        }
        bf16x8 bgv = *reinterpret_cast<const bf16x8*>(
            w_gate_up_bf16 + static_cast<size_t>(i_base + load_r) * H + k + load_c8);
        bf16x8 buv = *reinterpret_cast<const bf16x8*>(
            w_gate_up_bf16 + static_cast<size_t>(I + i_base + load_r) * H + k + load_c8);

        *reinterpret_cast<bf16x8*>(&smem_a[wave_id][load_r][load_c8]) = av;
        *reinterpret_cast<bf16x8*>(&smem_bg[wave_id][load_r][load_c8]) = bgv;
        *reinterpret_cast<bf16x8*>(&smem_bu[wave_id][load_r][load_c8]) = buv;
        asm volatile("" ::: "memory");

        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            v4bh fa = *reinterpret_cast<const v4bh*>(&smem_a[wave_id][mma_r][kk + mma_g * 4]);
            v4bh fbg = *reinterpret_cast<const v4bh*>(&smem_bg[wave_id][mma_r][kk + mma_g * 4]);
            v4bh fbu = *reinterpret_cast<const v4bh*>(&smem_bu[wave_id][mma_r][kk + mma_g * 4]);
            acc_g = hcu_mmac_16x16x16_bf16(fa, fbg, acc_g);
            acc_u = hcu_mmac_16x16x16_bf16(fa, fbu, acc_u);
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int col = i * 4 + mma_g;
        smem_cg[wave_id][mma_r][col] = acc_g[i];
        smem_cu[wave_id][mma_r][col] = acc_u[i];
    }
    __syncthreads();

    int m = tid >> 4;
    int n = tid & 15;
    int t = t_base + m;
    if (t < T) {
        float g_val = smem_cg[0][m][n] + smem_cg[1][m][n] + smem_cg[2][m][n] + smem_cg[3][m][n];
        float u_val = smem_cu[0][m][n] + smem_cu[1][m][n] + smem_cu[2][m][n] + smem_cu[3][m][n];
        ws_h_bf16[static_cast<size_t>(t) * I + i_base + n] =
            float_to_bf16_bits_rne(fast_silu(g_val) * u_val);
    }
}

template <int H, int I>
__launch_bounds__(256, 4)
__global__ void fused_shared_expert_stage2_mmac_kernel(
    const uint16_t* __restrict__ ws_h_bf16,
    const float* __restrict__ ws_g,
    const uint16_t* __restrict__ w_down_bf16,
    uint16_t* __restrict__ out_bf16,
    int T) {
    constexpr int NUM_WAVES = 4;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane = tid & 63;
    const int h_tile = blockIdx.x;
    const int t_block = blockIdx.y;
    const int h_base = h_tile * 64 + wave_id * 16;
    const int t_base = t_block * 16;

    __shared__ uint16_t smem_a[16][36];
    __shared__ uint16_t smem_b[NUM_WAVES][16][36];
    __shared__ float smem_g[16];

    if (tid < 16) {
        smem_g[tid] = ((t_base + tid) < T) ? ws_g[t_base + tid] : 0.0f;
    }

    const int load_r = lane >> 2;
    const int load_c8 = (lane & 3) * 8;
    const int mma_r = lane & 15;
    const int mma_g = lane >> 4;
    const bool valid_m = (t_base + load_r) < T;

    v4f acc = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k = 0; k < I; k += 32) {
        if (wave_id == 0) {
            bf16x8 av = {{0, 0, 0, 0, 0, 0, 0, 0}};
            if (valid_m) {
                av = *reinterpret_cast<const bf16x8*>(
                    ws_h_bf16 + static_cast<size_t>(t_base + load_r) * I + k + load_c8);
            }
            *reinterpret_cast<bf16x8*>(&smem_a[load_r][load_c8]) = av;
        }
        bf16x8 bv = *reinterpret_cast<const bf16x8*>(
            w_down_bf16 + static_cast<size_t>(h_base + load_r) * I + k + load_c8);
        *reinterpret_cast<bf16x8*>(&smem_b[wave_id][load_r][load_c8]) = bv;
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            v4bh fa = *reinterpret_cast<const v4bh*>(&smem_a[mma_r][kk + mma_g * 4]);
            v4bh fb = *reinterpret_cast<const v4bh*>(&smem_b[wave_id][mma_r][kk + mma_g * 4]);
            acc = hcu_mmac_16x16x16_bf16(fa, fb, acc);
        }
        __syncthreads();
    }

    int t = t_base + mma_r;
    if (t < T) {
        float g_s = smem_g[mma_r];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            out_bf16[static_cast<size_t>(t) * H + h_base + i * 4 + mma_g] =
                float_to_bf16_bits_rne(acc[i] * g_s);
        }
    }
}

template <int H, int I>
void dispatch_shared_expert(
    const uint16_t* x_ptr,
    const uint16_t* wgu_ptr,
    const uint16_t* wd_ptr,
    const uint16_t* weg_ptr,
    uint16_t* out_ptr,
    float* ws_h,
    float2* ws_gu,
    uint16_t* ws_h_bf16,
    float* ws_g,
    int32_t* ws_tile_cnt,
    int32_t* ws_barrier,
    int32_t* ws_d_gen,
    int T,
    hipStream_t stream) {
    if (T == 1) {
        int P = (I == 128) ? 32 : 64;
        hipLaunchKernelGGL(
            (fused_shared_expert_single_launch_kernel<H, I, 1>),
            dim3(P, 1), dim3(256), 0, stream,
            x_ptr, wgu_ptr, wd_ptr, weg_ptr, out_ptr, ws_h, ws_g, ws_barrier, ws_d_gen, T, P);
    } else if (T <= 16) {
        // Single-launch 64-CTA Persistent Split-K MMAC (handles T=2..16 -> beats AITER & GEMV!)
        constexpr int PK1 = 64 / (I / 16);  // 8 (I=128), 4 (I=256), 2 (I=512)
        hipLaunchKernelGGL(
            (fused_shared_expert_persistent_mmac_kernel<H, I, PK1, 1>),
            dim3(64), dim3(256), 0, stream,
            x_ptr, wgu_ptr, wd_ptr, weg_ptr, out_ptr, ws_gu, ws_h_bf16, ws_g,
            ws_tile_cnt, ws_barrier, ws_d_gen, T);
    } else if (T <= 32) {
        // Single-launch 64-CTA Persistent Split-K MMAC for T=17..32!
        constexpr int PK2 = 32 / (I / 16);  // 4 (I=128), 2 (I=256), 1 (I=512)
        hipLaunchKernelGGL(
            (fused_shared_expert_persistent_mmac_kernel<H, I, PK2, 2>),
            dim3(64), dim3(256), 0, stream,
            x_ptr, wgu_ptr, wd_ptr, weg_ptr, out_ptr, ws_gu, ws_h_bf16, ws_g,
            ws_tile_cnt, ws_barrier, ws_d_gen, T);
    } else {
        int t_blocks = (T + 15) / 16;
        TORCH_CHECK(t_blocks <= 65535, "T exceeds HIP grid.y limit");
        hipLaunchKernelGGL(
            (fused_shared_expert_stage1_mmac_kernel<H, I>),
            dim3(I / 16, t_blocks), dim3(256), 0, stream,
            x_ptr, wgu_ptr, weg_ptr, ws_h_bf16, ws_g, T);
        C10_HIP_CHECK(hipGetLastError());
        hipLaunchKernelGGL(
            (fused_shared_expert_stage2_mmac_kernel<H, I>),
            dim3(H / 64, t_blocks), dim3(256), 0, stream,
            ws_h_bf16, ws_g, wd_ptr, out_ptr, T);
    }
}

void fused_shared_expert_gated_forward(
    torch::Tensor x,
    torch::Tensor w_gate_up,
    torch::Tensor w_down,
    c10::optional<torch::Tensor> w_expert_gate,
    torch::Tensor out,
    torch::Tensor ws_h,
    torch::Tensor ws_gu,
    torch::Tensor ws_h_bf16,
    torch::Tensor ws_g,
    torch::Tensor ws_tile_cnt,
    torch::Tensor ws_barrier,
    torch::Tensor ws_d_gen) {
    TORCH_CHECK(x.is_cuda() && w_gate_up.is_cuda() && w_down.is_cuda() && out.is_cuda(),
                "Tensors must be on HCU");
    const auto dev = x.device();
    TORCH_CHECK(w_gate_up.device() == dev && w_down.device() == dev && out.device() == dev,
                "x, w_gate_up, w_down, out must be on the same device");
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && w_gate_up.dtype() == torch::kBFloat16 &&
                w_down.dtype() == torch::kBFloat16 && out.dtype() == torch::kBFloat16,
                "All weight/activation tensors must be bfloat16");
    TORCH_CHECK(x.is_contiguous() && w_gate_up.is_contiguous() && w_down.is_contiguous() &&
                out.is_contiguous(),
                "Tensors must be contiguous");
    TORCH_CHECK(x.dim() == 2 && w_gate_up.dim() == 2 && w_down.dim() == 2 && out.dim() == 2,
                "x, w_gate_up, w_down, out must be 2D");
    const int T = static_cast<int>(x.size(0));
    const int H = static_cast<int>(x.size(1));
    const int I = static_cast<int>(w_down.size(1));
    TORCH_CHECK(H == 2048, "Specialized for Qwen4-35B-A3B H=2048");
    TORCH_CHECK(I == 128 || I == 256 || I == 512,
                "I_local must be 128 (TP=4), 256 (TP=2), or 512 (replicated), got ", I);
    TORCH_CHECK(w_gate_up.size(0) == 2 * I && w_gate_up.size(1) == H, "w_gate_up shape mismatch");
    TORCH_CHECK(w_down.size(0) == H, "w_down shape mismatch");
    TORCH_CHECK(out.size(0) == T && out.size(1) == H, "out shape mismatch");
    if (T == 0) return;

    const uint16_t* weg_ptr = nullptr;
    if (w_expert_gate.has_value() && w_expert_gate.value().numel() > 0) {
        auto weg = w_expert_gate.value();
        TORCH_CHECK(weg.is_cuda() && weg.device() == dev && weg.is_contiguous() &&
                    weg.dtype() == torch::kBFloat16 && weg.numel() == H,
                    "w_expert_gate must be contiguous [1, H] bf16 CUDA tensor on the same device");
        weg_ptr = reinterpret_cast<const uint16_t*>(weg.data_ptr());
    }

    TORCH_CHECK(ws_h.is_cuda() && ws_h.device() == dev && ws_h.is_contiguous() &&
                ws_h.dtype() == torch::kFloat32,
                "ws_h must be contiguous float32 CUDA tensor on the same device");
    TORCH_CHECK(ws_gu.is_cuda() && ws_gu.device() == dev && ws_gu.is_contiguous() &&
                ws_gu.dtype() == torch::kFloat32,
                "ws_gu must be contiguous float32 CUDA tensor on the same device");
    TORCH_CHECK(ws_h_bf16.is_cuda() && ws_h_bf16.device() == dev && ws_h_bf16.is_contiguous() &&
                ws_h_bf16.dtype() == torch::kBFloat16,
                "ws_h_bf16 must be contiguous bfloat16 CUDA tensor on the same device");
    TORCH_CHECK(ws_g.is_cuda() && ws_g.device() == dev && ws_g.is_contiguous() &&
                ws_g.dtype() == torch::kFloat32,
                "ws_g must be contiguous float32 CUDA tensor on the same device");
    TORCH_CHECK(ws_tile_cnt.is_cuda() && ws_tile_cnt.device() == dev && ws_tile_cnt.is_contiguous() &&
                ws_tile_cnt.dtype() == torch::kInt32,
                "ws_tile_cnt must be contiguous int32 CUDA tensor on the same device");
    TORCH_CHECK(ws_barrier.is_cuda() && ws_barrier.device() == dev && ws_barrier.is_contiguous() &&
                ws_barrier.dtype() == torch::kInt32,
                "ws_barrier must be contiguous int32 CUDA tensor on the same device");
    TORCH_CHECK(ws_d_gen.is_cuda() && ws_d_gen.device() == dev && ws_d_gen.is_contiguous() &&
                ws_d_gen.dtype() == torch::kInt32,
                "ws_d_gen must be contiguous int32 CUDA tensor on the same device");

    const int64_t ti_elems = static_cast<int64_t>(T) * I;
    TORCH_CHECK(ws_g.numel() >= T, "ws_g too small");
    if (T == 1) {
        TORCH_CHECK(ws_h.numel() >= ti_elems, "ws_h too small");
        TORCH_CHECK(ws_barrier.numel() >= 1 && ws_d_gen.numel() >= 1,
                    "ws_barrier/ws_d_gen too small");
    } else if (T <= 32) {
        const int t_blks = (T <= 16) ? 1 : 2;
        const int num_tiles = (I / 16) * t_blks;
        const int pk = 64 / num_tiles;
        TORCH_CHECK(ws_h_bf16.numel() >= ti_elems, "ws_h_bf16 too small");
        TORCH_CHECK(ws_barrier.numel() >= 1 && ws_d_gen.numel() >= 1,
                    "ws_barrier/ws_d_gen too small");
        if (pk > 1) {
            TORCH_CHECK(ws_gu.numel() >= static_cast<int64_t>(pk) * ti_elems * 2,
                        "ws_gu too small");
            TORCH_CHECK(ws_tile_cnt.numel() >= num_tiles, "ws_tile_cnt too small");
        }
    } else {
        TORCH_CHECK(ws_h_bf16.numel() >= ti_elems, "ws_h_bf16 too small");
    }

    const at::hip::OptionalHIPGuardMasqueradingAsCUDA device_guard(dev);
    auto stream = at::hip::getCurrentHIPStream().stream();
    const uint16_t* x_ptr = reinterpret_cast<const uint16_t*>(x.data_ptr());
    const uint16_t* wgu_ptr = reinterpret_cast<const uint16_t*>(w_gate_up.data_ptr());
    const uint16_t* wd_ptr = reinterpret_cast<const uint16_t*>(w_down.data_ptr());
    uint16_t* out_ptr = reinterpret_cast<uint16_t*>(out.data_ptr());
    float* h_ptr = ws_h.data_ptr<float>();
    float2* gu_ptr = reinterpret_cast<float2*>(ws_gu.data_ptr());
    uint16_t* h_bf16_ptr = reinterpret_cast<uint16_t*>(ws_h_bf16.data_ptr());
    float* g_ptr = ws_g.data_ptr<float>();
    int32_t* tc_ptr = ws_tile_cnt.data_ptr<int32_t>();
    int32_t* b_ptr = ws_barrier.data_ptr<int32_t>();
    int32_t* dg_ptr = ws_d_gen.data_ptr<int32_t>();

    if (I == 128) {
        dispatch_shared_expert<2048, 128>(x_ptr, wgu_ptr, wd_ptr, weg_ptr, out_ptr, h_ptr, gu_ptr, h_bf16_ptr, g_ptr, tc_ptr, b_ptr, dg_ptr, T, stream);
    } else if (I == 256) {
        dispatch_shared_expert<2048, 256>(x_ptr, wgu_ptr, wd_ptr, weg_ptr, out_ptr, h_ptr, gu_ptr, h_bf16_ptr, g_ptr, tc_ptr, b_ptr, dg_ptr, T, stream);
    } else if (I == 512) {
        dispatch_shared_expert<2048, 512>(x_ptr, wgu_ptr, wd_ptr, weg_ptr, out_ptr, h_ptr, gu_ptr, h_bf16_ptr, g_ptr, tc_ptr, b_ptr, dg_ptr, T, stream);
    } else {
        TORCH_CHECK(false, "I_local must be 128 (TP=4), 256 (TP=2), or 512 (replicated), got ", I);
    }
    C10_HIP_CHECK(hipGetLastError());
}

// ============================================================================
// LARGE-T HYBRID EPILOGUES (T >= 32 for TP2/Repl, T >= 64 for TP4):
//   Pairs rocBLAS F.linear(w_gu) & F.linear(w_down) with:
//     1. fused_silu_mul_bf16_kernel (128-bit bf16x8, zero AITER overhead)
//     2. fused_expert_gate_scale_kernel (replaces F.linear(w_eg) + sigmoid + mul
//        = 3 kernels -> 1 tiny ~3us HIP kernel!)
// ============================================================================
__launch_bounds__(256, 4)
__global__ void fused_silu_mul_bf16_kernel(
    const uint16_t* __restrict__ gu_bf16,
    uint16_t* __restrict__ h_bf16,
    int T,
    int I) {
    // 1 CTA per token, 64 threads cover up to I=512 via bf16x8!
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int vec_i = I >> 3;  // 16 (I=128), 32 (I=256), 64 (I=512)
    if (tid >= vec_i) return;
    const size_t gu_row = static_cast<size_t>(t) * (2 * I);
    const bf16x8 gv = reinterpret_cast<const bf16x8*>(gu_bf16 + gu_row)[tid];
    const bf16x8 uv = reinterpret_cast<const bf16x8*>(gu_bf16 + gu_row + I)[tid];
    bf16x8 ov;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float g = bf16_bits_to_float(gv.v[j]);
        float u = bf16_bits_to_float(uv.v[j]);
        ov.v[j] = float_to_bf16_bits_rne((g * fast_sigmoid(g)) * u);
    }
    reinterpret_cast<bf16x8*>(h_bf16 + static_cast<size_t>(t) * I)[tid] = ov;
}

template <bool HAS_ROUTED_ADD>
__launch_bounds__(256, 4)
__global__ void fused_expert_gate_scale_add_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_eg_bf16,
    const uint16_t* __restrict__ mlp_bf16,
    const uint16_t* __restrict__ routed_bf16,
    uint16_t* __restrict__ out_bf16,
    int T) {
    // 1 CTA (256 threads) per token for H=2048:
    //   All 256 threads load 1 bf16x8 of x & w_eg -> 4-wave dot -> broadcast g ->
    //   all 256 threads compute out = (routed +) mlp * sigmoid(g) in ONE 128-bit coalesced sweep!
    //   Safe for in-place `out_bf16 == routed_bf16` (each thread reads & writes its own unique 8 elems).
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane = tid & 63;

    const size_t row_off = static_cast<size_t>(t) * 2048;
    const bf16x8 xv = reinterpret_cast<const bf16x8*>(x_bf16 + row_off)[tid];
    const bf16x8 wv = reinterpret_cast<const bf16x8*>(w_eg_bf16)[tid];
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc += bf16_bits_to_float(xv.v[j]) * bf16_bits_to_float(wv.v[j]);
    }
    acc = wave64_reduce_sum(acc);
    __shared__ float s_wave[4];
    if (lane == 0) s_wave[wave_id] = acc;
    __syncthreads();
    const float g = fast_sigmoid((s_wave[0] + s_wave[1]) + (s_wave[2] + s_wave[3]));

    const bf16x8 mv = reinterpret_cast<const bf16x8*>(mlp_bf16 + row_off)[tid];
    bf16x8 rv;
    if constexpr (HAS_ROUTED_ADD) {
        rv = reinterpret_cast<const bf16x8*>(routed_bf16 + row_off)[tid];
    }
    bf16x8 ov;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float val = bf16_bits_to_float(mv.v[j]) * g;
        if constexpr (HAS_ROUTED_ADD) {
            val += bf16_bits_to_float(rv.v[j]);
        }
        ov.v[j] = float_to_bf16_bits_rne(val);
    }
    reinterpret_cast<bf16x8*>(out_bf16 + row_off)[tid] = ov;
}

void fused_silu_mul_bf16_forward(torch::Tensor gu, torch::Tensor out_h) {
    TORCH_CHECK(gu.is_cuda() && out_h.is_cuda(), "gu and out_h must be CUDA tensors");
    TORCH_CHECK(out_h.device() == gu.device(), "gu and out_h must be on the same device");
    TORCH_CHECK(gu.is_contiguous() && out_h.is_contiguous(), "gu and out_h must be contiguous");
    TORCH_CHECK(gu.dtype() == torch::kBFloat16 && out_h.dtype() == torch::kBFloat16,
                "gu and out_h must be bfloat16");
    TORCH_CHECK(gu.dim() == 2 && out_h.dim() == 2, "gu and out_h must be 2D");
    const int T = static_cast<int>(gu.size(0));
    const int I = static_cast<int>(out_h.size(1));
    TORCH_CHECK(out_h.size(0) == T && gu.size(1) == 2 * I, "gu/out_h shape mismatch");
    TORCH_CHECK(I > 0 && (I & 7) == 0 && I <= 512,
                "I must be a multiple of 8 in (0, 512], got ", I);
    if (T == 0) return;
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA device_guard(gu.device());
    auto stream = at::hip::getCurrentHIPStream().stream();
    hipLaunchKernelGGL(
        fused_silu_mul_bf16_kernel, dim3(T), dim3(64), 0, stream,
        reinterpret_cast<const uint16_t*>(gu.data_ptr()),
        reinterpret_cast<uint16_t*>(out_h.data_ptr()),
        T, I);
    C10_HIP_CHECK(hipGetLastError());
}

void fused_expert_gate_scale_forward(
    torch::Tensor x,
    torch::Tensor w_eg,
    torch::Tensor mlp,
    torch::Tensor out) {
    TORCH_CHECK(x.is_cuda() && w_eg.is_cuda() && mlp.is_cuda() && out.is_cuda(),
                "x, w_eg, mlp, out must be CUDA tensors");
    const auto dev = x.device();
    TORCH_CHECK(w_eg.device() == dev && mlp.device() == dev && out.device() == dev,
                "x, w_eg, mlp, out must be on the same device");
    TORCH_CHECK(x.is_contiguous() && w_eg.is_contiguous() && mlp.is_contiguous() &&
                out.is_contiguous(),
                "x, w_eg, mlp, out must be contiguous");
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && w_eg.dtype() == torch::kBFloat16 &&
                mlp.dtype() == torch::kBFloat16 && out.dtype() == torch::kBFloat16,
                "x, w_eg, mlp, out must be bfloat16");
    TORCH_CHECK(x.dim() == 2 && mlp.dim() == 2 && out.dim() == 2, "x, mlp, out must be 2D");
    const int T = static_cast<int>(x.size(0));
    TORCH_CHECK(x.size(1) == 2048 && mlp.size(0) == T && mlp.size(1) == 2048 &&
                out.size(0) == T && out.size(1) == 2048,
                "Specialized for H=2048 with matching [T, 2048] tensors");
    TORCH_CHECK(w_eg.numel() == 2048, "w_eg must have 2048 elements");
    if (T == 0) return;
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA device_guard(dev);
    auto stream = at::hip::getCurrentHIPStream().stream();
    hipLaunchKernelGGL(
        (fused_expert_gate_scale_add_kernel<false>), dim3(T), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(x.data_ptr()),
        reinterpret_cast<const uint16_t*>(w_eg.data_ptr()),
        reinterpret_cast<const uint16_t*>(mlp.data_ptr()),
        static_cast<const uint16_t*>(nullptr),
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        T);
    C10_HIP_CHECK(hipGetLastError());
}

void fused_expert_gate_scale_add_forward(
    torch::Tensor x,
    torch::Tensor w_eg,
    torch::Tensor mlp,
    c10::optional<torch::Tensor> routed_out,
    torch::Tensor out) {
    TORCH_CHECK(x.is_cuda() && w_eg.is_cuda() && mlp.is_cuda() && out.is_cuda(),
                "x, w_eg, mlp, out must be CUDA tensors");
    const auto dev = x.device();
    TORCH_CHECK(w_eg.device() == dev && mlp.device() == dev && out.device() == dev,
                "x, w_eg, mlp, out must be on the same device");
    TORCH_CHECK(x.is_contiguous() && w_eg.is_contiguous() && mlp.is_contiguous() &&
                out.is_contiguous(),
                "x, w_eg, mlp, out must be contiguous");
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && w_eg.dtype() == torch::kBFloat16 &&
                mlp.dtype() == torch::kBFloat16 && out.dtype() == torch::kBFloat16,
                "x, w_eg, mlp, out must be bfloat16");
    TORCH_CHECK(x.dim() == 2 && mlp.dim() == 2 && out.dim() == 2, "x, mlp, out must be 2D");
    const int T = static_cast<int>(x.size(0));
    TORCH_CHECK(x.size(1) == 2048 && mlp.size(0) == T && mlp.size(1) == 2048 &&
                out.size(0) == T && out.size(1) == 2048,
                "Specialized for H=2048 with matching [T, 2048] tensors");
    TORCH_CHECK(w_eg.numel() == 2048, "w_eg must have 2048 elements");
    if (T == 0) return;
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA device_guard(dev);
    auto stream = at::hip::getCurrentHIPStream().stream();
    if (routed_out.has_value() && routed_out.value().numel() > 0) {
        const auto& r = routed_out.value();
        TORCH_CHECK(r.is_cuda() && r.device() == dev && r.is_contiguous() &&
                    r.dtype() == torch::kBFloat16 && r.dim() == 2 &&
                    r.size(0) == T && r.size(1) == 2048,
                    "routed_out must be contiguous [T, 2048] bfloat16 CUDA tensor on the same device");
        hipLaunchKernelGGL(
            (fused_expert_gate_scale_add_kernel<true>), dim3(T), dim3(256), 0, stream,
            reinterpret_cast<const uint16_t*>(x.data_ptr()),
            reinterpret_cast<const uint16_t*>(w_eg.data_ptr()),
            reinterpret_cast<const uint16_t*>(mlp.data_ptr()),
            reinterpret_cast<const uint16_t*>(r.data_ptr()),
            reinterpret_cast<uint16_t*>(out.data_ptr()),
            T);
    } else {
        hipLaunchKernelGGL(
            (fused_expert_gate_scale_add_kernel<false>), dim3(T), dim3(256), 0, stream,
            reinterpret_cast<const uint16_t*>(x.data_ptr()),
            reinterpret_cast<const uint16_t*>(w_eg.data_ptr()),
            reinterpret_cast<const uint16_t*>(mlp.data_ptr()),
            static_cast<const uint16_t*>(nullptr),
            reinterpret_cast<uint16_t*>(out.data_ptr()),
            T);
    }
    C10_HIP_CHECK(hipGetLastError());
}

}  // namespace moe
}  // namespace aiter

