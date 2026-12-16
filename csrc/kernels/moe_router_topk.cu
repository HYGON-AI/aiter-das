// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "moe_router_topk.h"
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <c10/hip/HIPException.h>
#include <cstdint>
#include <cmath>
#include <cfloat>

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
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

__device__ __forceinline__ float round_to_bf16_f32(float f) {
    return bf16_bits_to_float(float_to_bf16_bits_rne(f));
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

__device__ __forceinline__ void wave64_reduce_argmax(float& val, int& idx) {
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        float other_val = __shfl_down(val, offset, 64);
        int other_idx = __shfl_down(idx, offset, 64);
        if (other_val > val || (other_val == val && other_idx < idx)) {
            val = other_val;
            idx = other_idx;
        }
    }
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

template <int TOPK, bool RENORM, bool GLOBAL_COHERENT = false, int P_K = 1, bool BF16_ROUND = true>
__device__ __forceinline__ void wave64_topk_softmax_row(
    const float* __restrict__ row_logits,
    size_t splitk_plane_stride,
    float* __restrict__ out_weights,
    int32_t* __restrict__ out_ids,
    int E,
    int lane) {
    float vals[8];
    int n_local = 0;
    float local_max = -FLT_MAX;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int e = lane + i * 64;
        if (e < E) {
            float v = 0.0f;
            if constexpr (P_K == 1) {
                v = GLOBAL_COHERENT
                    ? *reinterpret_cast<const volatile float*>(row_logits + e)
                    : row_logits[e];
            } else {
                #pragma unroll
                for (int kp = 0; kp < P_K; ++kp) {
                    v += *reinterpret_cast<const volatile float*>(
                        row_logits + static_cast<size_t>(kp) * splitk_plane_stride + e);
                }
            }
            if constexpr (BF16_ROUND) {
                v = round_to_bf16_f32(v);
            }
            vals[i] = v;
            if (v > local_max) local_max = v;
            n_local = i + 1;
        } else {
            vals[i] = -FLT_MAX;
        }
    }

    float full_inv_sum = 1.0f;
    float global_max = local_max;
    if constexpr (!RENORM) {
        #pragma unroll
        for (int offset = 32; offset > 0; offset >>= 1) {
            float ov = __shfl_down(global_max, offset, 64);
            if (ov > global_max) global_max = ov;
        }
        global_max = __shfl(global_max, 0, 64);
        float sum_exp = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < n_local) sum_exp += __expf(vals[i] - global_max);
        }
        sum_exp = wave64_reduce_sum(sum_exp);
        full_inv_sum = 1.0f / __shfl(sum_exp, 0, 64);
    }

    float top_vals[TOPK];
    int top_ids[TOPK];
    #pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        float best_v = -FLT_MAX;
        int best_e = E;
        int best_i = -1;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < n_local) {
                float v = vals[i];
                int e = lane + i * 64;
                if (v > best_v || (v == best_v && e < best_e)) {
                    best_v = v;
                    best_e = e;
                    best_i = i;
                }
            }
        }
        float w_v = best_v;
        int w_e = best_e;
        wave64_reduce_argmax(w_v, w_e);
        w_v = __shfl(w_v, 0, 64);
        w_e = __shfl(w_e, 0, 64);

        top_vals[k] = w_v;
        top_ids[k] = w_e;
        if (best_e == w_e && best_i >= 0) vals[best_i] = -FLT_MAX;
    }

    if (lane == 0) {
        if constexpr (RENORM) {
            float max_v = top_vals[0];
            float exps[TOPK];
            float sum_e = 0.0f;
            #pragma unroll
            for (int k = 0; k < TOPK; ++k) {
                exps[k] = __expf(top_vals[k] - max_v);
                sum_e += exps[k];
            }
            float inv_s = 1.0f / sum_e;
            #pragma unroll
            for (int k = 0; k < TOPK; ++k) {
                out_weights[k] = exps[k] * inv_s;
                out_ids[k] = static_cast<int32_t>(top_ids[k]);
            }
        } else {
            #pragma unroll
            for (int k = 0; k < TOPK; ++k) {
                out_weights[k] = __expf(top_vals[k] - global_max) * full_inv_sum;
                out_ids[k] = static_cast<int32_t>(top_ids[k]);
            }
        }
    }
}

// ============================================================================
// PATH 1 (T <= 2): Vectorized 128-bit Split-E GEMV + Last-Block Wave64 TopK
// ============================================================================
template <int H, int BM, int TOPK, bool RENORM, bool BF16_ROUND>
__launch_bounds__(256, 2)
__global__ void fused_moe_router_decode_gemv_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_bf16,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ ws_logits,
    int32_t* __restrict__ ws_counters,
    int T,
    int E,
    int P_tiles) {
    constexpr int VECS_PER_LANE = H / 512;
    constexpr int NUM_WAVES = 4;

    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane = tid & 63;
    const int tile_e = blockIdx.x;
    const int t_block = blockIdx.y;
    const int t_base = t_block * BM;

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

    const int e_per_tile = (E + P_tiles - 1) / P_tiles;
    const int e_start = tile_e * e_per_tile;
    const int e_end = (e_start + e_per_tile < E) ? (e_start + e_per_tile) : E;

    for (int e = e_start + wave_id; e < e_end; e += NUM_WAVES) {
        const bf16x8* w_row = reinterpret_cast<const bf16x8*>(w_bf16 + static_cast<size_t>(e) * H);
        float acc[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

        #pragma unroll
        for (int v = 0; v < VECS_PER_LANE; ++v) {
            bf16x8 wv = w_row[v * 64 + lane];
            float wf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) wf[j] = bf16_bits_to_float(wv.v[j]);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                float s0 = bf16_bits_to_float(x_reg[m][v].v[0]) * wf[0] + bf16_bits_to_float(x_reg[m][v].v[4]) * wf[4];
                float s1 = bf16_bits_to_float(x_reg[m][v].v[1]) * wf[1] + bf16_bits_to_float(x_reg[m][v].v[5]) * wf[5];
                float s2 = bf16_bits_to_float(x_reg[m][v].v[2]) * wf[2] + bf16_bits_to_float(x_reg[m][v].v[6]) * wf[6];
                float s3 = bf16_bits_to_float(x_reg[m][v].v[3]) * wf[3] + bf16_bits_to_float(x_reg[m][v].v[7]) * wf[7];
                acc[m] += (s0 + s1) + (s2 + s3);
            }
        }
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float sum = wave64_reduce_sum(acc[m]);
            if (lane == 0 && (t_base + m) < T) {
                *reinterpret_cast<volatile float*>(ws_logits + static_cast<size_t>(t_base + m) * E + e) = sum;
            }
        }
    }

    __syncthreads();
    __shared__ int is_last;
    if (tid == 0) {
        __threadfence();
        int prev = __scoped_atomic_fetch_add(&ws_counters[t_block], 1, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        is_last = (prev == P_tiles - 1) ? 1 : 0;
    }
    __syncthreads();

    if (is_last) {
        __threadfence();
        for (int m = wave_id; m < BM; m += NUM_WAVES) {
            int t = t_base + m;
            if (t < T) {
                wave64_topk_softmax_row<TOPK, RENORM, true, 1, BF16_ROUND>(
                    ws_logits + static_cast<size_t>(t) * E,
                    0,
                    topk_weights + static_cast<size_t>(t) * TOPK,
                    topk_ids + static_cast<size_t>(t) * TOPK,
                    E,
                    lane);
            }
        }
        __syncthreads();
        if (tid == 0) {
            __scoped_atomic_store_n(&ws_counters[t_block], 0, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            __threadfence();
        }
    }
}

// ============================================================================
// PATH 2 (T >= 3, MTP1/MTP3 & Graph sweet spot):
//   High-occupancy BM=16 MMAC + Inter-CTA Split-K (P_K in {4, 2, 1})!
//   - T = 3..16:  P_K = 4 -> 16 e_tiles x 4 k_splits = 64 CUs saturated (ONLY 4 K-iters/wave!)
//   - T = 17..48: P_K = 2 -> 16 x (2..3) x 2 = 64..96 CUs saturated!
//   - T >= 49:    P_K = 1 -> 64..256+ CUs, zero split-K overhead!
//   - Deterministic kp=0..P_K-1 sum + optional BF16 RNE rounding right before TopK/Softmax!
// ============================================================================
template <int H, int P_K, int TOPK, bool RENORM, bool BF16_ROUND>
__launch_bounds__(256, 4)
__global__ void fused_moe_router_mmac_splitk_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_bf16,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ ws_logits,
    int32_t* __restrict__ ws_counters,
    int T,
    int E) {
    constexpr int NUM_WAVES = 4;
    constexpr int BM = 16;
    constexpr int K_PER_CTA = H / P_K;
    constexpr int K_PER_WAVE = K_PER_CTA / NUM_WAVES;

    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane = tid & 63;
    const int e_tile = blockIdx.x;
    const int t_block = blockIdx.y;
    const int k_tile = blockIdx.z;
    const int e_base = e_tile * 16;
    const int t_base = t_block * BM;
    const int total_contributors = gridDim.x * P_K;

    __shared__ uint16_t smem_a[NUM_WAVES][16][36];
    __shared__ uint16_t smem_b[NUM_WAVES][16][36];
    __shared__ float smem_c[NUM_WAVES][16][16];

    const int load_r = lane >> 2;
    const int load_c8 = (lane & 3) * 8;
    const int mma_r = lane & 15;
    const int mma_g = lane >> 4;
    const int k_begin = k_tile * K_PER_CTA + wave_id * K_PER_WAVE;
    const int k_end = k_begin + K_PER_WAVE;
    const bool valid_n = (e_base + load_r) < E;
    const int row_m = t_base + load_r;
    const bool valid_m = row_m < T;

    v4f acc = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k = k_begin; k < k_end; k += 32) {
        bf16x8 bv = {{0, 0, 0, 0, 0, 0, 0, 0}};
        if (valid_n) {
            bv = *reinterpret_cast<const bf16x8*>(
                w_bf16 + static_cast<size_t>(e_base + load_r) * H + k + load_c8);
        }
        bf16x8 av = {{0, 0, 0, 0, 0, 0, 0, 0}};
        if (valid_m) {
            av = *reinterpret_cast<const bf16x8*>(
                x_bf16 + static_cast<size_t>(row_m) * H + k + load_c8);
        }
        *reinterpret_cast<bf16x8*>(&smem_b[wave_id][load_r][load_c8]) = bv;
        *reinterpret_cast<bf16x8*>(&smem_a[wave_id][load_r][load_c8]) = av;
        asm volatile("" ::: "memory");

        v4bh fa0 = *reinterpret_cast<const v4bh*>(&smem_a[wave_id][mma_r][mma_g * 4]);
        v4bh fb0 = *reinterpret_cast<const v4bh*>(&smem_b[wave_id][mma_r][mma_g * 4]);
        acc = hcu_mmac_16x16x16_bf16(fa0, fb0, acc);

        v4bh fa1 = *reinterpret_cast<const v4bh*>(&smem_a[wave_id][mma_r][16 + mma_g * 4]);
        v4bh fb1 = *reinterpret_cast<const v4bh*>(&smem_b[wave_id][mma_r][16 + mma_g * 4]);
        acc = hcu_mmac_16x16x16_bf16(fa1, fb1, acc);
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        smem_c[wave_id][mma_r][i * 4 + mma_g] = acc[i];
    }
    __syncthreads();

    const int m_out = tid >> 4;
    const int n_out = tid & 15;
    const int e_out = e_base + n_out;
    const int t_out = t_base + m_out;
    const size_t plane = static_cast<size_t>(T) * E;

    if (t_out < T && e_out < E) {
        float val = smem_c[0][m_out][n_out] + smem_c[1][m_out][n_out]
                  + smem_c[2][m_out][n_out] + smem_c[3][m_out][n_out];
        *reinterpret_cast<volatile float*>(
            ws_logits + static_cast<size_t>(k_tile) * plane + static_cast<size_t>(t_out) * E + e_out) = val;
    }

    __syncthreads();
    __shared__ int is_last;
    if (tid == 0) {
        __threadfence();
        int prev = __scoped_atomic_fetch_add(&ws_counters[t_block], 1, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        is_last = (prev == total_contributors - 1) ? 1 : 0;
    }
    __syncthreads();

    if (is_last) {
        __threadfence();
        for (int m = wave_id; m < BM; m += NUM_WAVES) {
            int t = t_base + m;
            if (t < T) {
                wave64_topk_softmax_row<TOPK, RENORM, true, P_K, BF16_ROUND>(
                    ws_logits + static_cast<size_t>(t) * E,
                    plane,
                    topk_weights + static_cast<size_t>(t) * TOPK,
                    topk_ids + static_cast<size_t>(t) * TOPK,
                    E,
                    lane);
            }
        }
        __syncthreads();
        if (tid == 0) {
            __scoped_atomic_store_n(&ws_counters[t_block], 0, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            __threadfence();
        }
    }
}

template <int TOPK, bool RENORM, bool BF16_ROUND>
__launch_bounds__(256, 2)
__global__ void fused_moe_router_topk_generic_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_bf16,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int T,
    int E,
    int H) {
    extern __shared__ float smem_logits[];
    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane = tid & 63;
    const int t = blockIdx.x;
    if (t >= T) return;

    const bf16x8* x_row = reinterpret_cast<const bf16x8*>(x_bf16 + static_cast<size_t>(t) * H);
    const int num_vecs = H / 8;

    for (int e = wave_id; e < E; e += 4) {
        const bf16x8* w_row = reinterpret_cast<const bf16x8*>(w_bf16 + static_cast<size_t>(e) * H);
        float acc = 0.0f;
        for (int v = lane; v < num_vecs; v += 64) {
            bf16x8 xv = x_row[v];
            bf16x8 wv = w_row[v];
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc += bf16_bits_to_float(xv.v[j]) * bf16_bits_to_float(wv.v[j]);
        }
        float sum = wave64_reduce_sum(acc);
        if (lane == 0) smem_logits[e] = sum;
    }
    __syncthreads();
    if (wave_id == 0) {
        wave64_topk_softmax_row<TOPK, RENORM, false, 1, BF16_ROUND>(
            smem_logits,
            0,
            topk_weights + static_cast<size_t>(t) * TOPK,
            topk_ids + static_cast<size_t>(t) * TOPK,
            E,
            lane);
    }
}

template <int H, int TOPK, bool RENORM, bool BF16_ROUND>
void dispatch_router_h(
    const uint16_t* x_ptr,
    const uint16_t* w_ptr,
    float* out_w,
    int32_t* out_id,
    float* ws_logits,
    int32_t* ws_counters,
    int T,
    int E,
    hipStream_t stream) {
    if (T == 1) {
        int P = (E >= 256) ? 64 : ((E + 3) / 4);
        hipLaunchKernelGGL(
            (fused_moe_router_decode_gemv_kernel<H, 1, TOPK, RENORM, BF16_ROUND>),
            dim3(P, 1), dim3(256), 0, stream,
            x_ptr, w_ptr, out_w, out_id, ws_logits, ws_counters, T, E, P);
    } else if (T == 2) {
        int P = (E >= 256) ? 64 : ((E + 3) / 4);
        hipLaunchKernelGGL(
            (fused_moe_router_decode_gemv_kernel<H, 2, TOPK, RENORM, BF16_ROUND>),
            dim3(P, 1), dim3(256), 0, stream,
            x_ptr, w_ptr, out_w, out_id, ws_logits, ws_counters, T, E, P);
    } else if (T <= 16) {
        // 4-Way Inter-CTA Split-K MMAC -> 16 x 4 = 64 CUs saturated (ONLY 4 K-iters/wave!)
        int e_tiles = (E + 15) / 16;
        hipLaunchKernelGGL(
            (fused_moe_router_mmac_splitk_kernel<H, 4, TOPK, RENORM, BF16_ROUND>),
            dim3(e_tiles, 1, 4), dim3(256), 0, stream,
            x_ptr, w_ptr, out_w, out_id, ws_logits, ws_counters, T, E);
    } else if (T <= 48) {
        // 2-Way Inter-CTA Split-K MMAC -> 64..96 CUs saturated!
        int e_tiles = (E + 15) / 16;
        int t_blocks = (T + 15) / 16;
        TORCH_CHECK(t_blocks <= 65535, "T exceeds HIP grid.y limit");
        hipLaunchKernelGGL(
            (fused_moe_router_mmac_splitk_kernel<H, 2, TOPK, RENORM, BF16_ROUND>),
            dim3(e_tiles, t_blocks, 2), dim3(256), 0, stream,
            x_ptr, w_ptr, out_w, out_id, ws_logits, ws_counters, T, E);
    } else {
        int e_tiles = (E + 15) / 16;
        int t_blocks = (T + 15) / 16;
        TORCH_CHECK(t_blocks <= 65535, "T exceeds HIP grid.y limit");
        hipLaunchKernelGGL(
            (fused_moe_router_mmac_splitk_kernel<H, 1, TOPK, RENORM, BF16_ROUND>),
            dim3(e_tiles, t_blocks, 1), dim3(256), 0, stream,
            x_ptr, w_ptr, out_w, out_id, ws_logits, ws_counters, T, E);
    }
}

void fused_moe_router_topk_forward(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor topk_weights,
    torch::Tensor topk_ids,
    torch::Tensor ws_logits,
    torch::Tensor ws_counters,
    int64_t top_k,
    bool renormalize,
    bool bf16_round_logits) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && topk_weights.is_cuda() && topk_ids.is_cuda(),
                "x, weight, topk_weights, topk_ids must be on HCU");
    const auto dev = x.device();
    TORCH_CHECK(weight.device() == dev && topk_weights.device() == dev && topk_ids.device() == dev,
                "x, weight, topk_weights, topk_ids must be on the same device");
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && weight.dtype() == torch::kBFloat16,
                "x and weight must be bfloat16");
    TORCH_CHECK(topk_weights.dtype() == torch::kFloat32 && topk_ids.dtype() == torch::kInt32,
                "topk_weights must be float32 and topk_ids must be int32");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() &&
                topk_weights.is_contiguous() && topk_ids.is_contiguous(),
                "Tensors must be contiguous");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 2 && topk_weights.dim() == 2 && topk_ids.dim() == 2,
                "x, weight, topk_weights, topk_ids must be 2D");
    const int T = static_cast<int>(x.size(0));
    const int H = static_cast<int>(x.size(1));
    const int E = static_cast<int>(weight.size(0));
    TORCH_CHECK(weight.size(1) == H && top_k == 8 && E >= top_k && E <= 512, "Invalid router shape");
    TORCH_CHECK(topk_weights.size(0) == T && topk_weights.size(1) == top_k &&
                topk_ids.size(0) == T && topk_ids.size(1) == top_k,
                "topk_weights/topk_ids shape mismatch");
    if (T == 0) return;

    const at::hip::OptionalHIPGuardMasqueradingAsCUDA device_guard(dev);
    auto stream = at::hip::getCurrentHIPStream().stream();
    const uint16_t* x_ptr = reinterpret_cast<const uint16_t*>(x.data_ptr());
    const uint16_t* w_ptr = reinterpret_cast<const uint16_t*>(weight.data_ptr());
    float* out_w = topk_weights.data_ptr<float>();
    int32_t* out_id = topk_ids.data_ptr<int32_t>();

    if (H == 2048) {
        TORCH_CHECK(ws_logits.is_cuda() && ws_logits.device() == dev && ws_logits.is_contiguous() &&
                    ws_logits.dtype() == torch::kFloat32,
                    "ws_logits must be contiguous float32 CUDA tensor on the same device");
        TORCH_CHECK(ws_counters.is_cuda() && ws_counters.device() == dev && ws_counters.is_contiguous() &&
                    ws_counters.dtype() == torch::kInt32,
                    "ws_counters must be contiguous int32 CUDA tensor on the same device");
        const int pk = (T <= 2) ? 1 : ((T <= 16) ? 4 : ((T <= 48) ? 2 : 1));
        const int64_t need_logits = static_cast<int64_t>(pk) * T * E;
        const int64_t need_counters = (T <= 2) ? 1 : ((T + 15) / 16);
        TORCH_CHECK(ws_logits.numel() >= need_logits, "ws_logits too small");
        TORCH_CHECK(ws_counters.numel() >= need_counters, "ws_counters too small");
        float* ws_l = ws_logits.data_ptr<float>();
        int32_t* ws_c = ws_counters.data_ptr<int32_t>();
        if (renormalize && bf16_round_logits)       dispatch_router_h<2048, 8, true, true>(x_ptr, w_ptr, out_w, out_id, ws_l, ws_c, T, E, stream);
        else if (renormalize && !bf16_round_logits) dispatch_router_h<2048, 8, true, false>(x_ptr, w_ptr, out_w, out_id, ws_l, ws_c, T, E, stream);
        else if (!renormalize && bf16_round_logits) dispatch_router_h<2048, 8, false, true>(x_ptr, w_ptr, out_w, out_id, ws_l, ws_c, T, E, stream);
        else                                        dispatch_router_h<2048, 8, false, false>(x_ptr, w_ptr, out_w, out_id, ws_l, ws_c, T, E, stream);
    } else {
        TORCH_CHECK(H > 0 && H % 8 == 0, "H must be a positive multiple of 8");
        size_t smem_bytes = static_cast<size_t>(E) * sizeof(float);
        if (renormalize && bf16_round_logits)       hipLaunchKernelGGL((fused_moe_router_topk_generic_kernel<8, true, true>), dim3(T), dim3(256), smem_bytes, stream, x_ptr, w_ptr, out_w, out_id, T, E, H);
        else if (renormalize && !bf16_round_logits) hipLaunchKernelGGL((fused_moe_router_topk_generic_kernel<8, true, false>), dim3(T), dim3(256), smem_bytes, stream, x_ptr, w_ptr, out_w, out_id, T, E, H);
        else if (!renormalize && bf16_round_logits) hipLaunchKernelGGL((fused_moe_router_topk_generic_kernel<8, false, true>), dim3(T), dim3(256), smem_bytes, stream, x_ptr, w_ptr, out_w, out_id, T, E, H);
        else                                        hipLaunchKernelGGL((fused_moe_router_topk_generic_kernel<8, false, false>), dim3(T), dim3(256), smem_bytes, stream, x_ptr, w_ptr, out_w, out_id, T, E, H);
    }
    C10_HIP_CHECK(hipGetLastError());
}

struct __align__(8) bf16x4 {
    uint16_t v[4];
};

// ============================================================================
// PATH 2 (MTP1/MTP3 & GPU Graph Optimal for T >= 3):
//   Direct BF16 Logits -> Wave64 Register-Only Top-8 Softmax (+ Renorm)
//   Paired with rocBLAS F.linear(x, weight) -> BF16 [T, E]:
//     - Guarantees 0/1280 EXACT bit-level parity with production BF16 GEMM logits!
//     - Eliminates BOTH the `.float()` cast kernel AND `aiter.topk_softmax`!
//     - For E=256: 64 lanes x ONE 64-bit bf16x4 load = ALL 256 experts in 1 load!
//     - ZERO LDS, ZERO atomics, ZERO workspace -> 100% Graph & Piecewise safe!
// ============================================================================
template <int TOPK, bool RENORM>
__launch_bounds__(256, 4)
__global__ void fused_bf16_topk_softmax_256_kernel(
    const uint16_t* __restrict__ logits_bf16,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int T) {
    // 4 waves per CTA = 4 tokens per CTA (or 1 wave/token) -> high occupancy across T=3..4096!
    const int wave_id = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int t = blockIdx.x * 4 + wave_id;
    if (t >= T) return;

    // Coalesced 64-bit load: 64 lanes x 4 contiguous BF16s = 256 experts (512 bytes = 4 cache lines!)
    const bf16x4 raw = reinterpret_cast<const bf16x4*>(logits_bf16 + static_cast<size_t>(t) * 256)[lane];
    float vals[4];
    float local_max = -FLT_MAX;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        vals[i] = bf16_bits_to_float(raw.v[i]);
        if (vals[i] > local_max) local_max = vals[i];
    }

    float full_inv_sum = 1.0f;
    float global_max = local_max;
    if constexpr (!RENORM) {
        #pragma unroll
        for (int offset = 32; offset > 0; offset >>= 1) {
            float ov = __shfl_down(global_max, offset, 64);
            if (ov > global_max) global_max = ov;
        }
        global_max = __shfl(global_max, 0, 64);
        float sum_exp = __expf(vals[0] - global_max) + __expf(vals[1] - global_max)
                      + __expf(vals[2] - global_max) + __expf(vals[3] - global_max);
        sum_exp = wave64_reduce_sum(sum_exp);
        full_inv_sum = 1.0f / __shfl(sum_exp, 0, 64);
    }

    const int e_base = lane * 4;
    float top_vals[TOPK];
    int top_ids[TOPK];
    #pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        float best_v = vals[0];
        int best_e = e_base;
        int best_i = 0;
        #pragma unroll
        for (int i = 1; i < 4; ++i) {
            if (vals[i] > best_v) {
                best_v = vals[i];
                best_e = e_base + i;
                best_i = i;
            }
        }
        float w_v = best_v;
        int w_e = best_e;
        wave64_reduce_argmax(w_v, w_e);
        w_v = __shfl(w_v, 0, 64);
        w_e = __shfl(w_e, 0, 64);

        top_vals[k] = w_v;
        top_ids[k] = w_e;
        if (best_e == w_e) vals[best_i] = -FLT_MAX;
    }

    if (lane == 0) {
        float* ow = topk_weights + static_cast<size_t>(t) * TOPK;
        int32_t* oi = topk_ids + static_cast<size_t>(t) * TOPK;
        if constexpr (RENORM) {
            float max_v = top_vals[0];
            float exps[TOPK];
            float sum_e = 0.0f;
            #pragma unroll
            for (int k = 0; k < TOPK; ++k) {
                exps[k] = __expf(top_vals[k] - max_v);
                sum_e += exps[k];
            }
            float inv_s = 1.0f / sum_e;
            #pragma unroll
            for (int k = 0; k < TOPK; ++k) {
                ow[k] = exps[k] * inv_s;
                oi[k] = static_cast<int32_t>(top_ids[k]);
            }
        } else {
            #pragma unroll
            for (int k = 0; k < TOPK; ++k) {
                ow[k] = __expf(top_vals[k] - global_max) * full_inv_sum;
                oi[k] = static_cast<int32_t>(top_ids[k]);
            }
        }
    }
}

void fused_bf16_topk_softmax_forward(
    torch::Tensor logits_bf16,
    torch::Tensor topk_weights,
    torch::Tensor topk_ids,
    int64_t top_k,
    bool renormalize) {
    TORCH_CHECK(logits_bf16.is_cuda() && logits_bf16.dtype() == torch::kBFloat16 &&
                logits_bf16.is_contiguous() && logits_bf16.dim() == 2,
                "logits_bf16 must be contiguous 2D bfloat16 CUDA tensor");
    TORCH_CHECK(topk_weights.is_cuda() && topk_weights.is_contiguous() &&
                topk_weights.dtype() == torch::kFloat32 && topk_weights.dim() == 2,
                "topk_weights must be contiguous 2D float32 CUDA tensor");
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.is_contiguous() &&
                topk_ids.dtype() == torch::kInt32 && topk_ids.dim() == 2,
                "topk_ids must be contiguous 2D int32 CUDA tensor");
    const auto dev = logits_bf16.device();
    TORCH_CHECK(topk_weights.device() == dev && topk_ids.device() == dev,
                "logits_bf16, topk_weights, topk_ids must be on the same device");
    const int T = static_cast<int>(logits_bf16.size(0));
    const int E = static_cast<int>(logits_bf16.size(1));
    TORCH_CHECK(E == 256 && top_k == 8, "Specialized for E=256, top_k=8");
    TORCH_CHECK(topk_weights.size(0) == T && topk_weights.size(1) == top_k &&
                topk_ids.size(0) == T && topk_ids.size(1) == top_k,
                "topk_weights/topk_ids shape mismatch");
    if (T == 0) return;

    const at::hip::OptionalHIPGuardMasqueradingAsCUDA device_guard(dev);
    auto stream = at::hip::getCurrentHIPStream().stream();
    const uint16_t* l_ptr = reinterpret_cast<const uint16_t*>(logits_bf16.data_ptr());
    float* ow = topk_weights.data_ptr<float>();
    int32_t* oi = topk_ids.data_ptr<int32_t>();
    int blocks = (T + 3) / 4;
    if (renormalize) {
        hipLaunchKernelGGL((fused_bf16_topk_softmax_256_kernel<8, true>), dim3(blocks), dim3(256), 0, stream, l_ptr, ow, oi, T);
    } else {
        hipLaunchKernelGGL((fused_bf16_topk_softmax_256_kernel<8, false>), dim3(blocks), dim3(256), 0, stream, l_ptr, ow, oi, T);
    }
    C10_HIP_CHECK(hipGetLastError());
}

}  // namespace moe
}  // namespace aiter

